import asyncio
import base64
import io
import os
import tempfile
import threading
from collections import deque

import imageio
import numpy as np
from PIL import Image as PILImage
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.walker import PyBulletWalkerEnv


class EpisodeRecordCallback(BaseCallback):
    CHECKPOINT_INTERVAL = 100_000
    PROGRESS_INTERVAL = 2_000
    EARLY_PREVIEW_INTERVAL = 20_000   # fire a preview every 20K steps …
    EARLY_PREVIEW_UNTIL = 100_000     # … but only during the first 100K
    BEHAVIOR_KEYS = [
        "x_position", "forward_velocity", "lateral_velocity",
        "height", "uprightness", "energy", "angular_velocity_mag",
        "feet_on_ground", "action_smoothness", "symmetry_error", "posture_error",
    ]

    def __init__(self, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop, verbose=0):
        super().__init__(verbose)
        self.queue = queue
        self.loop = loop
        self.continue_event = threading.Event()
        self._stop = False
        self.new_env = None
        self._step_infos: list[dict] = []
        self._episode_lengths: deque = deque(maxlen=50)
        # Track episode returns ourselves (no Monitor wrapper)
        self._episode_returns: deque = deque(maxlen=50)
        self._current_ep_return = 0.0
        self._current_ep_len = 0

    def request_stop(self):
        self._stop = True
        self.continue_event.set()

    def _on_training_start(self) -> None:
        """Record one episode with the freshly-initialised (random) policy."""
        try:
            video_b64, video_type, _ = self._record_episode()
            asyncio.run_coroutine_threadsafe(
                self.queue.put({
                    "type": "preview",
                    "timestep": 0,
                    "video": video_b64,
                    "video_type": video_type,
                }),
                self.loop,
            )
        except Exception as exc:
            print(f"[preview T=0 ERROR] {exc}")

    def _on_step(self) -> bool:
        if self._stop:
            return False

        if self.num_timesteps % self.PROGRESS_INTERVAL == 0:
            mean_r = float(np.mean(list(self._episode_returns))) if self._episode_returns else 0.0
            asyncio.run_coroutine_threadsafe(
                self.queue.put({
                    "type": "progress",
                    "timestep": int(self.num_timesteps),
                    "mean_reward": round(mean_r, 2),
                }),
                self.loop,
            )

        # Track episode returns from the raw (un-normalized) rewards
        rewards = self.locals.get("rewards", [])
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for info in infos:
            self._step_infos.append(
                {k: info[k] for k in self.BEHAVIOR_KEYS if k in info}
            )

        for i in range(len(dones)):
            if i < len(rewards):
                self._current_ep_return += float(rewards[i])
            self._current_ep_len += 1
            if dones[i]:
                self._episode_returns.append(self._current_ep_return)
                self._episode_lengths.append(self._current_ep_len)
                self._current_ep_return = 0.0
                self._current_ep_len = 0

        # Fire a lightweight preview during the first 100 K steps (no critic, no blocking).
        # Skip the T=100K tick — that falls through to the full checkpoint below.
        if (
            0 < self.num_timesteps < self.EARLY_PREVIEW_UNTIL
            and self.num_timesteps % self.EARLY_PREVIEW_INTERVAL == 0
        ):
            try:
                video_b64, video_type, _ = self._record_episode()
                asyncio.run_coroutine_threadsafe(
                    self.queue.put({
                        "type": "preview",
                        "timestep": int(self.num_timesteps),
                        "video": video_b64,
                        "video_type": video_type,
                    }),
                    self.loop,
                )
            except Exception as exc:
                print(f"[preview T={self.num_timesteps} ERROR] {exc}")

        if self.num_timesteps > 0 and self.num_timesteps % self.CHECKPOINT_INTERVAL == 0:
            video_b64, video_type, critic_frames = self._record_episode()
            behavior = self._aggregate_behavior()
            self._step_infos.clear()

            mean_reward = float(np.mean(list(self._episode_returns))) if self._episode_returns else 0.0

            event = {
                "type": "checkpoint",
                "timestep": int(self.num_timesteps),
                "video": video_b64,
                "video_type": video_type,
                "critic_frames": critic_frames,
                "metrics": {"mean_reward": round(mean_reward, 2)},
                "behavior": behavior,
            }

            self.continue_event.clear()
            asyncio.run_coroutine_threadsafe(self.queue.put(event), self.loop)
            self.continue_event.wait()

            if self._stop:
                return False

            if self.new_env is not None:
                self.model.set_env(self.new_env)
                self.new_env = None
                print("[callback] env hot-swapped with new reward function")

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
        if self._episode_returns:
            result["episode_return"] = {
                "mean": round(float(np.mean(list(self._episode_returns))), 2),
                "max": round(float(np.max(list(self._episode_returns))), 2),
            }
        return result

    def _record_episode(self) -> tuple[str, str, list[str]]:
        """Record one episode for video + critic frames."""

        FPS = 30
        MAX_FRAMES = 900
        IDLE_FRAMES = 90
        MOVE_THRESHOLD = 0.02

        vec_norm: VecNormalize = self.model.get_env()
        render_env = PyBulletWalkerEnv(render_mode="rgb_array")

        frames = []
        idle_count = 0
        prev_obs = None

        try:
            raw_obs, _ = render_env.reset()
            done = False
            step = 0
            while not done and len(frames) < MAX_FRAMES:
                norm_obs = vec_norm.normalize_obs(raw_obs[np.newaxis])
                action, _ = self.model.predict(norm_obs, deterministic=True)
                raw_obs, _, terminated, truncated, _ = render_env.step(action[0])
                frame = render_env.render()
                if frame is not None:
                    frames.append(frame)

                if prev_obs is not None:
                    delta = float(np.max(np.abs(raw_obs[:13] - prev_obs[:13])))
                    if delta < MOVE_THRESHOLD:
                        idle_count += 1
                    else:
                        idle_count = 0
                    if idle_count >= IDLE_FRAMES:
                        print(f"[record] robot idle for {IDLE_FRAMES} steps, cutting early")
                        break
                prev_obs = raw_obs.copy()

                done = terminated or truncated
                step += 1
        finally:
            render_env.close()

        print(f"[record] captured {len(frames)} frames ({len(frames)/FPS:.1f}s), episode lasted {step} steps")

        if not frames:
            frames = [np.zeros((360, 480, 3), dtype=np.uint8)]

        video_type = "mp4"
        tmp_path = tempfile.mktemp(suffix=".mp4")
        try:
            writer = imageio.get_writer(tmp_path, fps=FPS, quality=5, macro_block_size=1)
            for f in frames:
                writer.append_data(f)
            writer.close()

            with open(tmp_path, "rb") as fh:
                video_b64 = base64.b64encode(fh.read()).decode("utf-8")

            fsize = os.path.getsize(tmp_path)
            print(f"[record] MP4 written: {fsize/1024:.0f} KB, {len(frames)} frames, {len(frames)/FPS:.1f}s")
        except Exception as exc:
            print(f"[record] MP4 FAILED: {exc}")
            video_type = "gif"
            buf = io.BytesIO()
            imageio.mimwrite(buf, frames, format="GIF", duration=int(1000 / FPS), loop=0)
            buf.seek(0)
            video_b64 = base64.b64encode(buf.read()).decode("utf-8")
            print(f"[record] GIF fallback: {len(buf.getvalue())/1024:.0f} KB")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        n = 10
        total = len(frames)
        indices = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)})
        critic_frames = []
        for rank, idx in enumerate(indices):
            img = PILImage.fromarray(frames[idx]).resize((240, 180), PILImage.BILINEAR)
            jbuf = io.BytesIO()
            img.save(jbuf, format="JPEG", quality=55)
            jbuf.seek(0)
            timestamp = idx / FPS
            critic_frames.append({
                "label": f"Frame {rank + 1}/{len(indices)} — t={timestamp:.1f}s (frame {idx}/{total})",
                "data": base64.b64encode(jbuf.read()).decode("utf-8"),
            })

        return video_b64, video_type, critic_frames


def make_normalized_env(raw_env):
    vec_env = DummyVecEnv([lambda: raw_env])
    return VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)


def run_training(norm_env, queue, loop, callback, total_timesteps=20_000_000):
    model = PPO(
        "MlpPolicy",
        norm_env,
        verbose=0,
        n_steps=4096,
        batch_size=256,
        learning_rate=3e-4,
        ent_coef=0.005,
        clip_range=0.2,
        n_epochs=10,
        gae_lambda=0.95,
        gamma=0.99,
        policy_kwargs={"net_arch": [256, 256]},
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    asyncio.run_coroutine_threadsafe(queue.put({"type": "done"}), loop)
