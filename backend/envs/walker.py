from typing import Callable

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data


class PyBulletWalkerEnv(gym.Env):
    """Humanoid walking environment powered by PyBullet."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self._physics_client_id = -1
        self._robot_id = -1
        self._plane_id = -1
        self._step_count = 0
        self._max_steps = 1000
        self._time_step = 1.0 / 240.0

        if render_mode == "human":
            self._physics_client_id = p.connect(p.GUI)
        else:
            self._physics_client_id = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(),
            physicsClientId=self._physics_client_id,
        )

        self._setup_simulation()

        self._controllable_joints = self._get_controllable_joints()
        num_joints = len(self._controllable_joints)

        # base_pos(3) + base_orn(4) + base_lin_vel(3) + base_ang_vel(3) + joint_pos(N) + joint_vel(N)
        obs_dim = 13 + num_joints * 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(num_joints,), dtype=np.float32
        )

    def _get_controllable_joints(self):
        joints = []
        for i in range(p.getNumJoints(self._robot_id, physicsClientId=self._physics_client_id)):
            info = p.getJointInfo(self._robot_id, i, physicsClientId=self._physics_client_id)
            if info[2] != p.JOINT_FIXED:
                joints.append(i)
        return joints

    def _disable_default_motors(self):
        """PyBullet enables a high-force velocity motor on every joint at load time.
        This acts as a rigid brake and prevents TORQUE_CONTROL from having any effect.
        Zeroing maxForce on all non-fixed joints removes the brake before we apply torques."""
        cid = self._physics_client_id
        for j in range(p.getNumJoints(self._robot_id, physicsClientId=cid)):
            info = p.getJointInfo(self._robot_id, j, physicsClientId=cid)
            if info[2] != p.JOINT_FIXED:
                p.setJointMotorControl2(
                    self._robot_id, j,
                    controlMode=p.VELOCITY_CONTROL,
                    force=0,
                    physicsClientId=cid,
                )

    def _setup_simulation(self):
        p.resetSimulation(physicsClientId=self._physics_client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self._physics_client_id)
        p.setTimeStep(self._time_step, physicsClientId=self._physics_client_id)
        self._plane_id = p.loadURDF(
            "plane.urdf", physicsClientId=self._physics_client_id
        )
        self._robot_id = p.loadURDF(
            "humanoid/humanoid.urdf",
            basePosition=[0, 0, 1.0],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False,
            physicsClientId=self._physics_client_id,
        )
        self._disable_default_motors()

    def _get_obs(self):
        cid = self._physics_client_id
        base_pos, base_orn = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=cid)
        base_vel, base_angvel = p.getBaseVelocity(self._robot_id, physicsClientId=cid)
        joint_states = p.getJointStates(self._robot_id, self._controllable_joints, physicsClientId=cid)
        joint_pos = [s[0] for s in joint_states]
        joint_vel = [s[1] for s in joint_states]
        return np.array(
            list(base_pos) + list(base_orn) + list(base_vel) + list(base_angvel) + joint_pos + joint_vel,
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._setup_simulation()
        self._controllable_joints = self._get_controllable_joints()
        self._step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        cid = self._physics_client_id
        max_force = 50.0
        for i, joint_idx in enumerate(self._controllable_joints):
            p.setJointMotorControl2(
                self._robot_id, joint_idx, p.TORQUE_CONTROL,
                force=float(action[i]) * max_force,
                physicsClientId=cid,
            )

        for _ in range(4):
            p.stepSimulation(physicsClientId=cid)

        self._step_count += 1
        obs = self._get_obs()

        base_pos, _ = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=cid)
        base_vel, _ = p.getBaseVelocity(self._robot_id, physicsClientId=cid)

        forward_velocity = base_vel[0]
        height = base_pos[2]
        alive_bonus = 1.0 if height > 0.5 else 0.0
        reward = forward_velocity + alive_bonus

        terminated = height < 0.3
        truncated = self._step_count >= self._max_steps

        info = {
            "x_position": float(base_pos[0]),
            "height": float(height),
            "forward_velocity": float(forward_velocity),
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        cid = self._physics_client_id
        base_pos, _ = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=cid)
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[base_pos[0], base_pos[1], 0.8],
            distance=3.0,
            yaw=90,
            pitch=-20,
            roll=0,
            upAxisIndex=2,
            physicsClientId=cid,
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=480 / 360, nearVal=0.1, farVal=100.0,
            physicsClientId=cid,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=480, height=360,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=cid,
        )
        return np.array(rgba, dtype=np.uint8).reshape(360, 480, 4)[:, :, :3]

    def close(self):
        if self._physics_client_id >= 0:
            try:
                p.disconnect(self._physics_client_id)
            except p.error:
                pass
            self._physics_client_id = -1


class CustomRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, reward_fn: Callable):
        super().__init__(env)
        self.reward_fn = reward_fn

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        custom_reward = self.reward_fn(obs, action, reward, info)
        return obs, float(custom_reward), terminated, truncated, info
