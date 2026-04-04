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
from planner import analyze_goal, decompose_goal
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
TOTAL_TIMESTEPS = 20_000_000
MAX_PHASES_PER_TASK = 2   # max critic-triggered reward rewrites per sub-task


@app.get("/")
async def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/train")
async def train(goal: str):
    async def event_stream():
        current_callback: EpisodeRecordCallback | None = None
        task_timestep_offset = 0   # cumulative steps from completed tasks

        try:
            # ── Step 1: analyse the high-level goal ────────────────────────
            spec = await asyncio.to_thread(analyze_goal, goal)
            yield f"data: {json.dumps({'type': 'goal_spec', **spec.to_dict()})}\n\n"

            # ── Step 2: decompose into ordered sub-tasks ────────────────────
            sub_tasks = await asyncio.to_thread(decompose_goal, goal, spec)
            yield f"data: {json.dumps({'type': 'task_decomposition', 'tasks': [t.to_dict() for t in sub_tasks]})}\n\n"

            timesteps_per_task = TOTAL_TIMESTEPS // max(len(sub_tasks), 1)

            # ── Step 3: train each sub-task in sequence ─────────────────────
            for task in sub_tasks:
                task_spec = task.to_focused_spec(spec)
                reward_fn_history: list[dict] = []
                metrics_history: list[dict] = []
                phase = 0

                # Generate reward function focused on this sub-task
                current_code = await asyncio.to_thread(generate_reward_function, task_spec)
                yield f"data: {json.dumps({'type': 'reward_fn', 'code': current_code, 'task_id': task.id})}\n\n"

                yield f"data: {json.dumps({'type': 'task_start', 'task': task.to_dict()})}\n\n"

                # Inner loop: phases within a single sub-task (critic can trigger
                # a reward-function rewrite up to MAX_PHASES_PER_TASK times).
                while phase < MAX_PHASES_PER_TASK:
                    phase += 1

                    reward_fn = parse_reward_function(current_code)
                    raw_env = CustomRewardWrapper(PyBulletWalkerEnv(), reward_fn)
                    norm_env = make_normalized_env(raw_env)

                    loop = asyncio.get_running_loop()
                    queue: asyncio.Queue = asyncio.Queue()
                    current_callback = EpisodeRecordCallback(queue, loop)

                    thread = threading.Thread(
                        target=run_training,
                        args=(norm_env, queue, loop, current_callback),
                        kwargs={"total_timesteps": timesteps_per_task},
                        daemon=True,
                    )
                    thread.start()

                    restarting = False

                    while True:
                        event = await queue.get()

                        if event["type"] == "done":
                            break

                        if event["type"] == "progress":
                            # Offset the timestep so the frontend sees a global
                            # monotonically increasing counter across all tasks.
                            fwd = dict(event)
                            fwd["timestep"] = event["timestep"] + task_timestep_offset
                            fwd["task_id"] = task.id
                            yield f"data: {json.dumps(fwd)}\n\n"
                            continue

                        if event["type"] == "preview":
                            fwd = dict(event)
                            fwd["timestep"] = event["timestep"] + task_timestep_offset
                            fwd["task_id"] = task.id
                            yield f"data: {json.dumps(fwd)}\n\n"
                            continue

                        # ── checkpoint ─────────────────────────────────────
                        global_ts = event["timestep"] + task_timestep_offset
                        checkpoint_entry = {
                            "timestep": global_ts,
                            "task_id": task.id,
                            "phase": phase,
                            "mean_reward": event["metrics"]["mean_reward"],
                        }
                        if "behavior" in event:
                            checkpoint_entry["behavior"] = event["behavior"]
                        metrics_history.append(checkpoint_entry)

                        event["timestep"] = global_ts
                        event["task_id"] = task.id
                        event["phase"] = phase

                        try:
                            critic_response = await asyncio.to_thread(
                                evaluate_checkpoint,
                                task_spec,
                                metrics_history,
                                event.get("critic_frames"),
                            )
                        except Exception as critic_err:
                            print(f"[critic ERROR] {critic_err} — defaulting to continue")
                            critic_response = {
                                "status": "continue",
                                "reasoning": f"Critic call failed ({critic_err}), defaulting to continue.",
                                "suggestion": "",
                            }
                        event["critic"] = critic_response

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

                            while True:
                                e = await queue.get()
                                if e["type"] == "done":
                                    break

                            await asyncio.to_thread(thread.join, 10)
                            current_callback = None

                            if phase < MAX_PHASES_PER_TASK:
                                current_code = await asyncio.to_thread(
                                    generate_reward_function, task_spec, reward_fn_history
                                )
                                yield f"data: {json.dumps({'type': 'reward_fn', 'code': current_code, 'task_id': task.id})}\n\n"
                                restarting = True

                            break

                        current_callback.continue_event.set()

                    if not restarting:
                        break

                # Advance the global timestep counter before moving to the next task
                task_timestep_offset += timesteps_per_task
                yield f"data: {json.dumps({'type': 'task_complete', 'task_id': task.id})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except (GeneratorExit, asyncio.CancelledError):
            pass
        except Exception as exc:
            import traceback
            print(f"[event_stream ERROR] {traceback.format_exc()}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
        finally:
            if current_callback is not None:
                current_callback.request_stop()

    return StreamingResponse(event_stream(), media_type="text/event-stream")
