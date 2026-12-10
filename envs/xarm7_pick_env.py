"""Gym environment: xArm7 picking up a cube (scene from envs/xarm7_scene.py).

Same interface as gym-hil's PandaPickCubeGymEnv, so that gym-hil's wrappers
(keyboard, viewer, gripper penalty) and LeRobot's recorder work unchanged:
  - action (7,): [dx, dy, dz, rx, ry, rz, grasp]. dx, dy, dz are gripper
    displacements in metres (gym-hil's EEActionWrapper turns the keyboard's
    -1/0/+1 into +-2.5 cm). rx, ry, rz are ignored: the gripper always
    points down. grasp in [-1, 1] closes (+) or opens (-) the gripper.
  - observation: "agent_pos" (18,) = 7 joint angles, 7 joint velocities,
    gripper command (0-255), gripper tip position (3); and with image_obs,
    "pixels" = {"front", "wrist"} images (128x128 RGB).

What changes compared to the Panda: the target gripper position is turned
into 7 target joint angles by inverse kinematics (envs/xarm7_ik.py), sent
to the xArm7 position servos (option B, docs/decisions.md).
"""

from typing import Any, Literal

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from envs.xarm7_ik import XArm7IK
from envs.xarm7_scene import build_model

MAX_GRIPPER_COMMAND = 255.0
IMAGE_SIZE = 128  # same as gym-hil

# Box in which the gripper tip (link_tcp) may move, in metres (table frame).
# z >= 0.01: link_tcp is ~1 cm below the finger pads, so the fingers never
# touch the table (see docs/decisions.md).
CARTESIAN_BOUNDS = np.array([[0.20, -0.30, 0.01], [0.65, 0.30, 0.45]])
# Area where the cube may be placed at reset (x, y).
BLOCK_SAMPLING_BOUNDS = np.array([[0.30, -0.15], [0.50, 0.15]])
BLOCK_DEFAULT_XY = np.array([0.40, 0.0])  # right below the gripper at home
LIFT_SUCCESS = 0.10  # the cube must be lifted 10 cm, like gym-hil's Panda


class XArm7PickCubeEnv(gym.Env):
    """xArm7 + table + cube, controlled by gripper displacements."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        seed: int = 0,
        control_dt: float = 0.1,
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        random_block_position: bool = False,
    ):
        self._model = build_model()
        self._data = mujoco.MjData(self._model)
        self._n_substeps = int(round(control_dt / self._model.opt.timestep))
        self.render_mode = render_mode
        self.image_obs = image_obs
        self._random_block_position = random_block_position
        self._rng = np.random.default_rng(seed)

        # Robot ids (joint addresses, not joint ids: the cube's free joint
        # comes first in this model).
        self._ik = XArm7IK(self._model)
        self._arm_qpos = self._ik.qpos_ids
        self._arm_dofs = self._ik.dof_ids
        self._arm_ctrl = np.array([self._model.actuator(f"act{i}").id for i in range(1, 8)])
        self._gripper_ctrl = self._model.actuator("gripper").id
        self._tcp_site = self._model.site("link_tcp").id
        self._block_z = self._model.geom("block").size[2]

        # Renderer for the two recording cameras.
        self._viewer = mujoco.Renderer(self._model, height=IMAGE_SIZE, width=IMAGE_SIZE)
        self._cameras = ("front", "wrist")

        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        agent_box = spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32)
        image_box = spaces.Box(0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        if image_obs:
            self.observation_space = spaces.Dict(
                {"pixels": spaces.Dict({"front": image_box, "wrist": image_box}), "agent_pos": agent_box}
            )
        else:
            self.observation_space = spaces.Dict(
                {"agent_pos": agent_box, "environment_state": spaces.Box(-np.inf, np.inf, (3,), dtype=np.float32)}
            )

    # Accessors used by gym-hil's wrappers (viewer, gripper penalty).
    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    def get_gripper_pose(self) -> np.ndarray:
        """Gripper command, 0 (open) to 255 (closed), like gym-hil."""
        return np.array([self._data.ctrl[self._gripper_ctrl]], dtype=np.float32)

    def get_robot_state(self) -> np.ndarray:
        """7 joint angles, 7 joint velocities, gripper command, gripper tip position (18 values)."""
        return np.concatenate(
            [
                self._data.qpos[self._arm_qpos],
                self._data.qvel[self._arm_dofs],
                self.get_gripper_pose(),
                self._data.site_xpos[self._tcp_site],
            ]
        ).astype(np.float32)

    def reset(self, seed=None, **kwargs) -> tuple[dict, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Robot at home, gripper open, servos holding the home angles.
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._model.key("home").id)
        self._data.ctrl[self._arm_ctrl] = self._ik.q_home
        self._data.ctrl[self._gripper_ctrl] = 0.0

        # Cube on the table.
        if self._random_block_position:
            block_xy = self._rng.uniform(*BLOCK_SAMPLING_BOUNDS)
        else:
            block_xy = BLOCK_DEFAULT_XY
        self._data.joint("block").qpos[:3] = (*block_xy, self._block_z)
        self._data.joint("block").qpos[3:] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self._model, self._data)

        # The target pose starts where the gripper is: home position, pointing down.
        self._q_cmd = self._ik.q_home.copy()
        self._target_pos, self._target_quat = self._ik.forward(self._q_cmd)
        self._z_init = self._data.sensor("block_pos").data[2]
        return self._compute_observation(), {}

    def apply_action(self, action: np.ndarray) -> None:
        """Move the target, solve the IK, send angles to the servos, simulate control_dt."""
        dx, dy, dz, _rx, _ry, _rz, grasp = action
        # 1. Target gripper position, kept inside the allowed box.
        self._target_pos = np.clip(self._target_pos + np.array([dx, dy, dz]), *CARTESIAN_BOUNDS)
        # 2. Inverse kinematics -> 7 target joint angles -> position servos.
        self._q_cmd = self._ik.solve(self._target_pos, self._target_quat, self._q_cmd)
        self._data.ctrl[self._arm_ctrl] = self._q_cmd
        # 3. Gripper: grasp in [-1, 1] changes the command (same rule as gym-hil).
        g = self._data.ctrl[self._gripper_ctrl] / MAX_GRIPPER_COMMAND
        self._data.ctrl[self._gripper_ctrl] = np.clip(g + grasp, 0.0, 1.0) * MAX_GRIPPER_COMMAND
        # 4. Physics: the servos compute the torques, MuJoCo simulates.
        for _ in range(self._n_substeps):
            mujoco.mj_step(self._model, self._data)

    def step(self, action: np.ndarray):
        self.apply_action(action)
        obs = self._compute_observation()
        block_pos = self._data.sensor("block_pos").data
        lift = block_pos[2] - self._z_init
        success = bool(lift > LIFT_SUCCESS)
        reward = float(success)
        # Stop if the cube was pushed out of the work area.
        out_of_bounds = bool(
            np.any(block_pos[:2] < BLOCK_SAMPLING_BOUNDS[0] - 0.05)
            or np.any(block_pos[:2] > BLOCK_SAMPLING_BOUNDS[1] + 0.05)
        )
        return obs, reward, success or out_of_bounds, False, {"succeed": success}

    def render(self) -> list[np.ndarray]:
        """Images of the front and wrist cameras."""
        frames = []
        for camera in self._cameras:
            self._viewer.update_scene(self._data, camera=camera)
            frames.append(self._viewer.render())
        return frames

    def _compute_observation(self) -> dict:
        robot_state = self.get_robot_state()
        if self.image_obs:
            front, wrist = self.render()
            return {"pixels": {"front": front, "wrist": wrist}, "agent_pos": robot_state}
        block_pos = self._data.sensor("block_pos").data.astype(np.float32)
        return {"agent_pos": robot_state, "environment_state": block_pos}

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
