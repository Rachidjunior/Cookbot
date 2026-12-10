"""Inverse kinematics for the xArm7 (option B in docs/decisions.md).

Problem: we know where we want the gripper (a target position, gripper
pointing down) and we need the 7 joint angles that put it there. These
angles are then sent to the xArm7 position servos, which compute the
torques themselves.

Method: differential IK with damped least squares, a standard method.
The Jacobian J (6 x 7) tells how the gripper pose moves when each joint
moves a little: d(pose) = J @ d(q). We invert this relation to find the
small joint change d(q) that reduces the pose error, and repeat a few
times until the error is tiny.

  dq = J^T (J J^T + lambda^2 I)^-1 error

lambda ("damping") keeps dq small near singular postures (e.g. arm fully
stretched), where a plain inverse would ask for huge joint changes.

The xArm7 has 7 joints for a 6-dimensional pose (3 position + 3
orientation): there are infinitely many solutions (the "elbow" can move
while the gripper stays still). We use that freedom to stay close to the
home posture ("nullspace" term), so the arm does not drift into strange
postures over time.
"""

import mujoco
import numpy as np

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
TCP_SITE = "link_tcp"


def orientation_error(target_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    """Rotation from current to target orientation, as a 3D vector (axis * angle, world frame)."""
    current_inv = np.zeros(4)
    mujoco.mju_negQuat(current_inv, current_quat)
    error_quat = np.zeros(4)
    mujoco.mju_mulQuat(error_quat, target_quat, current_inv)
    error = np.zeros(3)
    mujoco.mju_quat2Vel(error, error_quat, 1.0)
    return error


class XArm7IK:
    """Compute xArm7 joint angles that place the gripper at a target pose."""

    def __init__(
        self,
        model: mujoco.MjModel,
        damping: float = 0.05,
        max_iters: int = 20,
        tolerance: float = 1e-4,
        posture_gain: float = 0.05,
    ):
        self.model = model
        # Private copy of the simulation state: the IK "imagines" joint angles
        # here and never touches the real simulation.
        self.data = mujoco.MjData(model)
        self.site_id = model.site(TCP_SITE).id
        joints = [model.joint(name) for name in ARM_JOINTS]
        self.qpos_ids = np.array([j.qposadr[0] for j in joints])
        self.dof_ids = np.array([j.dofadr[0] for j in joints])
        self.q_min = np.array([j.range[0] for j in joints])
        self.q_max = np.array([j.range[1] for j in joints])
        self.q_home = model.key("home").qpos[self.qpos_ids].copy()
        self.damping = damping
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.posture_gain = posture_gain
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gripper (TCP) position and quaternion for joint angles q."""
        self.data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # needed by mj_jacSite
        pos = self.data.site_xpos[self.site_id].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site_id])
        return pos, quat

    def solve(self, target_pos: np.ndarray, target_quat: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        """Joint angles placing the gripper at (target_pos, target_quat), starting from q_init."""
        q = q_init.copy()
        identity6 = np.eye(6)
        identity7 = np.eye(len(q))
        for _ in range(self.max_iters):
            pos, quat = self.forward(q)
            error = np.concatenate([target_pos - pos, orientation_error(target_quat, quat)])
            if np.linalg.norm(error) < self.tolerance:
                break

            # Jacobian of the gripper pose w.r.t. the 7 arm joints (6 x 7).
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            jac = np.vstack([self._jacp, self._jacr])[:, self.dof_ids]

            # Damped least squares step towards the target.
            jac_pinv = jac.T @ np.linalg.inv(jac @ jac.T + self.damping**2 * identity6)
            dq = jac_pinv @ error

            # Nullspace: move towards the home posture without moving the gripper.
            nullspace = identity7 - jac_pinv @ jac
            dq += nullspace @ (self.posture_gain * (self.q_home - q))

            q = np.clip(q + dq, self.q_min, self.q_max)
        return q
