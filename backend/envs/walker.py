import gymnasium as gym
from typing import Callable


class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, reward_fn: Callable):
        super().__init__(env)
        self.reward_fn = reward_fn

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        custom_reward = self.reward_fn(obs, action, reward, info)
        return obs, float(custom_reward), terminated, truncated, info
