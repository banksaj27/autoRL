import math
from typing import Callable

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data


HUMAN_JOINT_LIMITS = {
    "chest":          (-0.4,  0.4),
    "neck":           (-0.3,  0.3),
    "right_shoulder": (-1.2,  0.5),
    "right_elbow":    ( 0.0,  2.4),
    "left_shoulder":  (-1.2,  0.5),
    "left_elbow":     ( 0.0,  2.4),
    "right_hip":      (-0.8,  1.5),
    "right_knee":     (-2.4,  0.0),
    "right_ankle":    (-0.5,  0.5),
    "left_hip":       (-0.8,  1.5),
    "left_knee":      (-2.4,  0.0),
    "left_ankle":     (-0.5,  0.5),
}

STANDING_POSE = {
    "chest":          0.0,
    "neck":           0.0,
    "right_shoulder": -0.2,
    "right_elbow":    0.3,
    "left_shoulder":  -0.2,
    "left_elbow":     0.3,
    "right_hip":      0.1,
    "right_knee":     -0.3,
    "right_ankle":    0.0,
    "left_hip":       0.1,
    "left_knee":      -0.3,
    "left_ankle":     0.0,
}

# Indices into _joint_names for symmetric pairs (left, right)
_SYMMETRIC_PAIRS = [
    ("right_hip",      "left_hip"),
    ("right_knee",     "left_knee"),
    ("right_ankle",    "left_ankle"),
    ("right_shoulder", "left_shoulder"),
    ("right_elbow",    "left_elbow"),
]


def _angle_to_quat(angle: float) -> list[float]:
    half = angle / 2.0
    return [math.sin(half), 0.0, 0.0, math.cos(half)]


class PyBulletWalkerEnv(gym.Env):
    """Humanoid walker with rich, dense, action-level reward."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    _POSITION_GAIN = 0.3
    _VELOCITY_GAIN = 0.1
    _MAX_FORCE = 250.0

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self._physics_client_id = -1
        self._robot_id = -1
        self._plane_id = -1
        self._step_count = 0
        self._max_steps = 3000
        self._time_step = 1.0 / 240.0
        self._prev_action = None

        if render_mode == "human":
            self._physics_client_id = p.connect(p.GUI)
        else:
            self._physics_client_id = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath(),
            physicsClientId=self._physics_client_id,
        )

        self._setup_simulation()
        self._init_joint_info()
        self._build_symmetric_indices()

        num_joints = len(self._controllable_joints)
        obs_dim = 13 + num_joints * 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(num_joints,), dtype=np.float32
        )

    def _init_joint_info(self):
        cid = self._physics_client_id
        self._controllable_joints = []
        self._joint_names = []
        self._joint_types = []
        for i in range(p.getNumJoints(self._robot_id, physicsClientId=cid)):
            info = p.getJointInfo(self._robot_id, i, physicsClientId=cid)
            if info[2] != p.JOINT_FIXED:
                self._controllable_joints.append(i)
                name = info[1].decode() if isinstance(info[1], bytes) else str(info[1])
                self._joint_names.append(name)
                self._joint_types.append(info[2])
        self._joint_limits = [
            HUMAN_JOINT_LIMITS.get(name, (-0.5, 0.5))
            for name in self._joint_names
        ]
        self._name_to_idx = {n: i for i, n in enumerate(self._joint_names)}

    def _build_symmetric_indices(self):
        self._sym_pairs = []
        for r_name, l_name in _SYMMETRIC_PAIRS:
            if r_name in self._name_to_idx and l_name in self._name_to_idx:
                self._sym_pairs.append(
                    (self._name_to_idx[r_name], self._name_to_idx[l_name])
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
            basePosition=[0, 0, 1.1],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False,
            physicsClientId=self._physics_client_id,
        )

    def _apply_motor(self, idx: int, target_angle: float):
        cid = self._physics_client_id
        joint_idx = self._controllable_joints[idx]
        jtype = self._joint_types[idx]

        if jtype == p.JOINT_SPHERICAL:
            p.setJointMotorControlMultiDof(
                self._robot_id, joint_idx, p.POSITION_CONTROL,
                targetPosition=_angle_to_quat(target_angle),
                positionGain=self._POSITION_GAIN,
                velocityGain=self._VELOCITY_GAIN,
                force=[self._MAX_FORCE] * 3,
                physicsClientId=cid,
            )
        else:
            p.setJointMotorControl2(
                self._robot_id, joint_idx, p.POSITION_CONTROL,
                targetPosition=target_angle,
                positionGain=self._POSITION_GAIN,
                velocityGain=self._VELOCITY_GAIN,
                force=self._MAX_FORCE,
                physicsClientId=cid,
            )

    def _set_standing_pose(self):
        cid = self._physics_client_id

        # Hard-reset every joint to its standing target before any physics runs.
        # Revolute joints use resetJointState; spherical joints require
        # resetJointStateMultiDof with a quaternion.
        for i, (joint_idx, name) in enumerate(
            zip(self._controllable_joints, self._joint_names)
        ):
            target = STANDING_POSE.get(name, 0.0)
            if self._joint_types[i] == p.JOINT_REVOLUTE:
                p.resetJointState(
                    self._robot_id, joint_idx,
                    targetValue=target, targetVelocity=0.0,
                    physicsClientId=cid,
                )
            elif self._joint_types[i] == p.JOINT_SPHERICAL:
                p.resetJointStateMultiDof(
                    self._robot_id, joint_idx,
                    targetValue=_angle_to_quat(target),
                    targetVelocity=[0.0, 0.0, 0.0],
                    physicsClientId=cid,
                )

        # Re-anchor the base to upright after joint resets (they can shift COM).
        p.resetBasePositionAndOrientation(
            self._robot_id,
            [0.0, 0.0, 0.95],
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=cid,
        )
        p.resetBaseVelocity(
            self._robot_id, [0, 0, 0], [0, 0, 0], physicsClientId=cid
        )

        # Let motors hold the pose for ~1 second of sim time so the robot
        # settles into a stable upright stance before the episode begins.
        for _ in range(300):
            for i, name in enumerate(self._joint_names):
                target = STANDING_POSE.get(name, 0.0)
                self._apply_motor(i, target)
            p.stepSimulation(physicsClientId=cid)

    def _get_foot_contacts(self):
        """Check ground contact for the two feet (right_ankle link, left_ankle link)."""
        cid = self._physics_client_id
        right_foot = self._name_to_idx.get("right_ankle")
        left_foot = self._name_to_idx.get("left_ankle")
        r_contact = l_contact = False
        if right_foot is not None:
            pts = p.getContactPoints(
                self._robot_id, self._plane_id,
                linkIndexA=self._controllable_joints[right_foot],
                physicsClientId=cid,
            )
            r_contact = len(pts) > 0
        if left_foot is not None:
            pts = p.getContactPoints(
                self._robot_id, self._plane_id,
                linkIndexA=self._controllable_joints[left_foot],
                physicsClientId=cid,
            )
            l_contact = len(pts) > 0
        return r_contact, l_contact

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
        self._init_joint_info()
        self._build_symmetric_indices()
        self._set_standing_pose()
        self._step_count = 0
        self._prev_action = None
        return self._get_obs(), {}

    def step(self, action):
        cid = self._physics_client_id
        action = np.asarray(action, dtype=np.float32)

        for i, (lower, upper) in enumerate(self._joint_limits):
            target_pos = lower + (float(action[i]) + 1.0) * 0.5 * (upper - lower)
            self._apply_motor(i, target_pos)

        for _ in range(4):
            p.stepSimulation(physicsClientId=cid)

        self._step_count += 1
        obs = self._get_obs()

        base_pos, base_orn = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=cid)
        base_vel, base_angvel = p.getBaseVelocity(self._robot_id, physicsClientId=cid)

        height = float(base_pos[2])
        forward_velocity = float(base_vel[0])
        lateral_velocity = float(base_vel[1])
        vertical_velocity = float(base_vel[2])

        qx, qy, qz, qw = base_orn
        uprightness = 1.0 - 2.0 * (qx * qx + qy * qy)

        energy = float(np.sum(np.square(action)))
        angular_velocity_mag = float(np.sqrt(sum(v**2 for v in base_angvel)))

        # --- Foot contact ---
        r_foot, l_foot = self._get_foot_contacts()
        feet_on_ground = int(r_foot) + int(l_foot)

        # --- Action smoothness (penalize jerk) ---
        if self._prev_action is not None:
            action_delta = float(np.sum(np.square(action - self._prev_action)))
        else:
            action_delta = 0.0
        self._prev_action = action.copy()

        # --- Joint velocities ---
        n_joints = len(self._controllable_joints)
        joint_vels = obs[13 + n_joints:]
        joint_vel_mag = float(np.sum(np.square(joint_vels)))

        # --- Symmetry: how similar are left/right joint angles ---
        joint_pos_arr = obs[13:13 + n_joints]
        symmetry_error = 0.0
        for ri, li in self._sym_pairs:
            symmetry_error += (joint_pos_arr[ri] - joint_pos_arr[li]) ** 2
        symmetry_error = float(symmetry_error)

        # --- Posture: how close to standing pose ---
        posture_error = 0.0
        for i, name in enumerate(self._joint_names):
            if name in STANDING_POSE:
                posture_error += (joint_pos_arr[i] - STANDING_POSE[name]) ** 2
        posture_error = float(posture_error)

        # --- Head height (world z of neck link = top of torso / base of head) ---
        head_height = height  # fallback
        if "neck" in self._name_to_idx:
            neck_link_idx = self._controllable_joints[self._name_to_idx["neck"]]
            link_state = p.getLinkState(self._robot_id, neck_link_idx, physicsClientId=cid)
            head_height = float(link_state[0][2])

        # ===== DENSE REWARD (every single step) =====
        alive_bonus = 1.0
        upright_reward = max(0.0, uprightness) * 3.0
        height_reward = max(0.0, height - 0.3) * 2.0
        foot_reward = 0.5 * feet_on_ground
        posture_bonus = max(0.0, 2.0 - posture_error)
        smoothness_penalty = -0.02 * action_delta
        energy_penalty = -0.005 * energy
        spin_penalty = -0.1 * angular_velocity_mag
        joint_vel_penalty = -0.001 * joint_vel_mag
        lateral_penalty = -0.3 * abs(lateral_velocity)
        vertical_penalty = -0.2 * abs(vertical_velocity)

        reward = (
            alive_bonus
            + upright_reward
            + height_reward
            + foot_reward
            + posture_bonus
            + smoothness_penalty
            + energy_penalty
            + spin_penalty
            + joint_vel_penalty
            + lateral_penalty
            + vertical_penalty
        )

        terminated = (height < 0.3 and uprightness < 0.3) or height < 0.15
        truncated = self._step_count >= self._max_steps

        info = {
            "x_position": float(base_pos[0]),
            "height": height,
            "head_height": head_height,
            "forward_velocity": forward_velocity,
            "lateral_velocity": lateral_velocity,
            "vertical_velocity": vertical_velocity,
            "uprightness": float(uprightness),
            "energy": energy,
            "angular_velocity_mag": angular_velocity_mag,
            "feet_on_ground": feet_on_ground,
            "right_foot_contact": r_foot,
            "left_foot_contact": l_foot,
            "action_smoothness": action_delta,
            "joint_vel_magnitude": joint_vel_mag,
            "symmetry_error": symmetry_error,
            "posture_error": posture_error,
            "step": self._step_count,
            # Individual reward components for debugging / Claude reward engineering
            "reward_components": {
                "alive": alive_bonus,
                "upright": round(upright_reward, 4),
                "height": round(height_reward, 4),
                "foot_contact": round(foot_reward, 4),
                "posture": round(posture_bonus, 4),
                "smoothness": round(smoothness_penalty, 4),
                "energy": round(energy_penalty, 4),
                "spin": round(spin_penalty, 4),
                "joint_vel": round(joint_vel_penalty, 4),
                "lateral": round(lateral_penalty, 4),
                "vertical": round(vertical_penalty, 4),
            },
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        cid = self._physics_client_id
        base_pos, _ = p.getBasePositionAndOrientation(self._robot_id, physicsClientId=cid)
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[base_pos[0], base_pos[1], 0.8],
            distance=3.0, yaw=90, pitch=-20, roll=0, upAxisIndex=2,
            physicsClientId=cid,
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=90, aspect=480 / 360, nearVal=0.1, farVal=100.0,
            physicsClientId=cid,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=480, height=360,
            viewMatrix=view_matrix, projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER, physicsClientId=cid,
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
