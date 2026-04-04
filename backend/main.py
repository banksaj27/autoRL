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
MAX_PHASES = 3


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/train")
async def train(goal: str):
    async def event_stream():
        current_callback: EpisodeRecordCallback | None = None

        try:
            # ── Step 1: parse the goal into a structured spec ──────────────
            spec = await asyncio.to_thread(analyze_goal, goal)
            yield f"data: {json.dumps({'type': 'goal_spec', **spec.to_dict()})}\n\n"

            reward_fn_history: list[dict] = []
            metrics_history: list[dict] = []
            phase = 0

            # ── Generate the first reward function ─────────────────────────
            current_code = await asyncio.to_thread(generate_reward_function, spec)
            yield f"data: {json.dumps({'type': 'reward_fn', 'code': current_code})}\n\n"

            # ── Outer loop: one iteration = one training phase ─────────────
            # Each phase starts a fresh PPO model. The critic (which now sees
            # the actual GIF) can trigger a full restart when it detects reward
            # hacking or stagnation.
            while phase < MAX_PHASES:
                phase += 1
                yield f"data: {json.dumps({'type': 'phase', 'phase': phase, 'max_phases': MAX_PHASES})}\n\n"

                reward_fn = parse_reward_function(current_code)
                raw_env = CustomRewardWrapper(PyBulletWalkerEnv(), reward_fn)
                norm_env = make_normalized_env(raw_env)

                loop = asyncio.get_running_loop()
                queue: asyncio.Queue = asyncio.Queue()
                current_callback = EpisodeRecordCallback(queue, loop)

                thread = threading.Thread(
                    target=run_training,
                    args=(norm_env, queue, loop, current_callback),
                    daemon=True,
                )
                thread.start()

                restarting = False

                # ── Inner loop: drain checkpoint events for this phase ──────
                while True:
                    event = await queue.get()

                    if event["type"] == "done":
                        break

                    if event["type"] == "progress":
                        yield f"data: {json.dumps(event)}\n\n"
                        continue

                    checkpoint_entry = {
                        "timestep": event["timestep"],
                        "phase": phase,
                        "mean_reward": event["metrics"]["mean_reward"],
                    }
                    if "behavior" in event:
                        checkpoint_entry["behavior"] = event["behavior"]
                    metrics_history.append(checkpoint_entry)

                    event["phase"] = phase

                    # Call the critic — if it fails for any reason (API error,
                    # bad JSON, timeout) default to "continue" so training never
                    # stalls waiting for a continue_event that never gets set.
                    try:
                        critic_response = await asyncio.to_thread(
                            evaluate_checkpoint, spec, metrics_history, event.get("critic_frames")
                        )
                    except Exception as critic_err:
                        print(f"[critic ERROR] {critic_err} — defaulting to continue")
                        critic_response = {
                            "status": "continue",
                            "reasoning": f"Critic call failed ({critic_err}), defaulting to continue.",
                            "suggestion": "",
                        }
                    event["critic"] = critic_response

                    # Strip internal fields before sending to frontend —
                    # critic_frames (8 JPEGs) would bloat the SSE payload for no benefit.
                    frontend_event = {k: v for k, v in event.items() if k != "critic_frames"}
                    yield f"data: {json.dumps(frontend_event)}\n\n"

                    if critic_response.get("status") in ("intervene", "stuck"):
                        reward_fn_history.append({
                            "code": current_code,
                            "failure_reason": (
                                f"{critic_response.get('reasoning', '')} "
                                f"Suggestion: {critic_response.get('suggestion', '')}"
                            ),
                        })

                        current_callback.request_stop()

                        # Drain until training thread confirms it has stopped
                        while True:
                            e = await queue.get()
                            if e["type"] == "done":
                                break

                        await asyncio.to_thread(thread.join, 10)
                        current_callback = None

                        if phase < MAX_PHASES:
                            current_code = await asyncio.to_thread(
                                generate_reward_function, spec, reward_fn_history
                            )  # reward_fn_history is passed as prior_failures
                            yield f"data: {json.dumps({'type': 'reward_fn', 'code': current_code})}\n\n"
                            restarting = True

                        break

                    current_callback.continue_event.set()

                if not restarting:
                    break

            if phase >= MAX_PHASES:
                yield f"data: {json.dumps({'type': 'max_phases', 'phases': phase})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except (GeneratorExit, asyncio.CancelledError):
            pass
        except Exception as exc:
            import traceback
            err_msg = traceback.format_exc()
            print(f"[event_stream ERROR] {err_msg}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
        finally:
            if current_callback is not None:
                current_callback.request_stop()

    return StreamingResponse(event_stream(), media_type="text/event-stream")
