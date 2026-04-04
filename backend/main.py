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
from trainer import EpisodeRecordCallback, run_training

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
        # Step 1: decompose the goal into a structured spec
        spec = await asyncio.to_thread(analyze_goal, goal)
        yield f"data: {json.dumps({'type': 'goal_spec', **spec.to_dict()})}\n\n"

        # Step 2: generate initial reward function from the structured spec
        code = await asyncio.to_thread(generate_reward_function, spec)
        yield f"data: {json.dumps({'type': 'reward_fn', 'code': code})}\n\n"

        reward_fn = parse_reward_function(code)
        env = CustomRewardWrapper(PyBulletWalkerEnv(), reward_fn)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        callback = EpisodeRecordCallback(queue, loop, reward_fn=reward_fn)

        thread = threading.Thread(
            target=run_training,
            args=(env, queue, loop, callback),
            daemon=True,
        )
        thread.start()

        metrics_history = []

        while True:
            event = await queue.get()

            if event["type"] == "done":
                break

            metrics_history.append(
                {
                    "timestep": event["timestep"],
                    "mean_reward": event["metrics"]["mean_reward"],
                }
            )

            # Critic evaluates the GIF visually + metrics trend
            critic_response = await asyncio.to_thread(
                evaluate_checkpoint, spec, metrics_history, event.get("gif")
            )
            event["critic"] = critic_response

            if critic_response.get("status") in ("intervene", "stuck"):
                # Regenerate using the same spec — preserves the goal understanding
                new_code = await asyncio.to_thread(generate_reward_function, spec)
                yield f"data: {json.dumps({'type': 'reward_fn', 'code': new_code})}\n\n"
                new_fn = parse_reward_function(new_code)
                new_env = CustomRewardWrapper(PyBulletWalkerEnv(), new_fn)
                callback.new_env = new_env
                callback.reward_fn = new_fn

            yield f"data: {json.dumps(event)}\n\n"

            callback.continue_event.set()

        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        thread.join(timeout=5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
