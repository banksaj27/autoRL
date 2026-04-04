import asyncio
import base64
import io
import threading
from collections import deque

import imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.walker import PyBulletWalkerEnv


class EpisodeRecordCallback(BaseCallback):
    """Records a GIF every N timesteps, collects rich behavioral metrics,
    and pauses for the critic before resuming. Supports clean stop requests
    so the training thread can be terminated and restarted with a fresh policy."""

    CHECKPOINT_INTERVAL = 10_000
    BEHAVIOR_KEYS = [
        "x_position", "forward_velocity", "lateral_velocity",
        "height", "uprightness", "energy", "angular_velocity_mag",
    ]

    def __init__(
        self,
        queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
        verbose=0,
    ):
        super().__init__(verbose)
        self.queue = queue
        self.loop = loop
        self.continue_event = threading.Event()
        self._stop = False

        self._step_infos: list[dict] = []
        self._episode_lengths: deque = deque(maxlen=20)

    def request_stop(self):
        """Signal the training thread to stop. Wakes continue_event so the
        thread exits cleanly even if it's blocked waiting for the critic."""
        self._stop = True
        self.continue_event.set()

    PROGRESS_INTERVAL = 500

    def _on_step(self) -> bool:
        if self._stop:
            return False

        # Non-blocking live timestep ticker for the frontend
        if self.num_timesteps % self.PROGRESS_INTERVAL == 0:
            asyncio.run_coroutine_threadsafe(
                self.queue.put({"type": "progress", "timestep": int(self.num_timesteps)}),
                self.loop,
            )

        infos = self.locals.get("infos", [])
        for info in infos:
            self._step_infos.append(
                {k: info[k] for k in self.BEHAVIOR_KEYS if k in info}
            )

        dones = self.locals.get("dones", [])
        for i, done in enumerate(dones):
            if done and "step" in infos[i]:
                self._episode_lengths.append(infos[i]["step"])

        if self.num_timesteps > 0 and self.num_timesteps % self.CHECKPOINT_INTERVAL == 0:
            gif_b64 = self._record_episode()
            behavior = self._aggregate_behavior()
            self._step_infos.clear()

            mean_reward = 0.0
            if self.model.ep_info_buffer and len(self.model.ep_info_buffer) > 0:
                rewards = [ep["r"] for ep in self.model.ep_info_buffer]
                mean_reward = float(np.mean(rewards[-10:]))

            event = {
                "type": "checkpoint",
                "timestep": int(self.num_timesteps),
                "gif": gif_b64,
                "metrics": {"mean_reward": mean_reward},
                "behavior": behavior,
            }

            self.continue_event.clear()
            asyncio.run_coroutine_threadsafe(self.queue.put(event), self.loop)
            self.continue_event.wait()

            if self._stop:
                return False

        return True

    def _aggregate_behavior(self) -> dict:
        if not self._step_infos:
            return {}
        result = {}
        for key in self.BEHAVIOR_KEYS:
            vals = [s[key] for s in self._step_infos if key in s]
            if vals:
                arr = np.array(vals)
                result[key] = {
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                }
        if self._episode_lengths:
            result["episode_length"] = {
                "mean": round(float(np.mean(list(self._episode_lengths))), 1),
            }
        return result

    def _record_episode(self) -> str:
        """Roll out one deterministic episode, normalizing observations using
        the training env's running VecNormalize statistics."""
        vec_norm: VecNormalize = self.model.get_env()
        render_env = PyBulletWalkerEnv(render_mode="rgb_array")
        try:
            raw_obs, _ = render_env.reset()
            frames = []
            done = False
            step = 0
            while not done and step < 500:
                norm_obs = vec_norm.normalize_obs(raw_obs[np.newaxis])
                action, _ = self.model.predict(norm_obs, deterministic=True)
                raw_obs, _, terminated, truncated, _ = render_env.step(action[0])
                frame = render_env.render()
                if frame is not None and step % 2 == 0:
                    frames.append(frame)
                done = terminated or truncated
                step += 1
        finally:
            render_env.close()

        if not frames:
            frames = [np.zeros((180, 240, 3), dtype=np.uint8)]

        buf = io.BytesIO()
        # duration=100ms → 10 fps (was 33ms/30fps), keeps file size manageable
        imageio.mimwrite(buf, frames, format="GIF", duration=100, loop=0)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")


def make_normalized_env(raw_env):
    vec_env = DummyVecEnv([lambda: raw_env])
    return VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)


def run_training(norm_env, queue, loop, callback, total_timesteps=500_000):
    model = PPO(
        "MlpPolicy",
        norm_env,
        verbose=0,
        n_steps=4096,        # larger rollout → more varied experience per update
        batch_size=128,
        learning_rate=3e-4,
        ent_coef=0.05,       # higher entropy bonus → much more exploration
        clip_range=0.2,
        n_epochs=10,
        gae_lambda=0.95,
        gamma=0.99,
        policy_kwargs={"net_arch": [256, 256]},
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    asyncio.run_coroutine_threadsafe(queue.put({"type": "done"}), loop)
