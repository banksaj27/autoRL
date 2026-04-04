import asyncio
import base64
import io
import threading

import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from envs.walker import PyBulletWalkerEnv


class EpisodeRecordCallback(BaseCallback):
    """Records a GIF every 20k timesteps, puts checkpoint events on an async queue,
    and waits for the main thread to signal before resuming training."""

    def __init__(
        self,
        queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
        reward_fn=None,
        verbose=0,
    ):
        super().__init__(verbose)
        self.queue = queue
        self.loop = loop
        self.reward_fn = reward_fn
        self.continue_event = threading.Event()
        self.new_env = None

    def _on_step(self) -> bool:
        if self.num_timesteps > 0 and self.num_timesteps % 10000 == 0:
            gif_b64 = self._record_episode()

            mean_reward = 0.0
            if self.model.ep_info_buffer and len(self.model.ep_info_buffer) > 0:
                rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                mean_reward = float(np.mean(rewards[-10:]))

            event = {
                "type": "checkpoint",
                "timestep": int(self.num_timesteps),
                "gif": gif_b64,
                "metrics": {"mean_reward": mean_reward},
            }

            self.continue_event.clear()
            asyncio.run_coroutine_threadsafe(self.queue.put(event), self.loop)
            self.continue_event.wait()

            if self.new_env is not None:
                self.model.set_env(self.new_env)
                self.new_env = None

        return True

    def _record_episode(self) -> str:
        render_env = PyBulletWalkerEnv(render_mode="rgb_array")
        try:
            frames = []
            obs, _ = render_env.reset()
            done = False
            step = 0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = render_env.step(action)
                # Capture every 3rd frame to keep GIF small
                if step % 3 == 0:
                    frame = render_env.render()
                    if frame is not None:
                        # Halve resolution: 480x360 → 240x180
                        small = frame[::2, ::2]
                        frames.append(small)
                step += 1
                done = terminated or truncated
        finally:
            render_env.close()

        if not frames:
            frames = [np.zeros((180, 240, 3), dtype=np.uint8)]

        buf = io.BytesIO()
        # duration=100ms → 10 fps (was 33ms/30fps), keeps file size manageable
        imageio.mimwrite(buf, frames, format="GIF", duration=100, loop=0)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")


def run_training(env, queue, loop, callback, total_timesteps=500000):
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        ent_coef=0.01,       # encourage exploration so it doesn't lock into local optima
        clip_range=0.2,
        n_epochs=10,
        gae_lambda=0.95,
        gamma=0.99,
        policy_kwargs={"net_arch": [256, 256]},
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    asyncio.run_coroutine_threadsafe(queue.put({"type": "done"}), loop)
