import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from agent import generate_reward_function, parse_reward_function
from critic import evaluate_checkpoint
from envs.walker import CustomRewardWrapper, PyBulletWalkerEnv
from planner import analyze_goal
from trainer import EpisodeRecordCallback, make_normalized_env, run_training

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/train")
async def train(goal: str):
    async def event_stream():
        # ── Step 1: parse the goal into a structured spec ──────────────────
        spec = await asyncio.to_thread(analyze_goal, goal)
        yield f"data: {json.dumps({'type': 'goal_spec', **spec.to_dict()})}\n\n"

        reward_fn_history: list[dict] = []
        metrics_history: list[dict] = []
        phase = 0

        # ── Generate the first reward function ─────────────────────────────
        current_code = await asyncio.to_thread(generate_reward_function, spec)
        yield f"data: {json.dumps({'type': 'reward_fn', 'code': current_code})}\n\n"

        # ── Outer loop: one iteration = one training phase ─────────────────
        # Each phase starts a fresh PPO model from scratch. The critic can
        # trigger a restart at any checkpoint, which stops the current thread,
        # generates a new reward function, and begins a new phase.
        while True:
            phase += 1
            yield f"data: {json.dumps({'type': 'phase', 'phase': phase})}\n\n"

            reward_fn = parse_reward_function(current_code)
            raw_env = CustomRewardWrapper(PyBulletWalkerEnv(), reward_fn)
            norm_env = make_normalized_env(raw_env)

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            callback = EpisodeRecordCallback(queue, loop)

            thread = threading.Thread(
                target=run_training,
                args=(norm_env, queue, loop, callback),
                daemon=True,
            )
            thread.start()

            restarting = False

            # ── Inner loop: drain checkpoint events for this phase ──────────
            while True:
                event = await queue.get()

                if event["type"] == "done":
                    break

                checkpoint_entry = {
                    "timestep": event["timestep"],
                    "phase": phase,
                    "mean_reward": event["metrics"]["mean_reward"],
                }
                if "behavior" in event:
                    checkpoint_entry["behavior"] = event["behavior"]
                metrics_history.append(checkpoint_entry)

                event["phase"] = phase
                critic_response = await asyncio.to_thread(
                    evaluate_checkpoint, spec, metrics_history
                )
                event["critic"] = critic_response

                # Always stream the checkpoint so the frontend updates before we pause
                yield f"data: {json.dumps(event)}\n\n"

                if critic_response.get("status") in ("intervene", "stuck"):
                    # Record why this reward function failed
                    reward_fn_history.append({
                        "code": current_code,
                        "failure_reason": (
                            f"{critic_response.get('reasoning', '')} "
                            f"Suggestion: {critic_response.get('suggestion', '')}"
                        ),
                    })

                    # Stop the training thread cleanly (wakes continue_event)
                    callback.request_stop()

                    # Drain remaining events until the thread confirms it's done
                    while True:
                        e = await queue.get()
                        if e["type"] == "done":
                            break

                    await asyncio.to_thread(thread.join, 10)

                    # Generate new reward function informed by the full failure history
                    current_code = await asyncio.to_thread(
                        generate_reward_function, spec, reward_fn_history
                    )
                    yield f"data: {json.dumps({'type': 'reward_fn', 'code': current_code})}\n\n"

                    restarting = True
                    break  # exit inner loop → outer loop starts new phase

                # Critic said "continue" — let training resume
                callback.continue_event.set()

            if not restarting:
                break  # training finished naturally

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
