"""Test the xArm7 inverse kinematics controller (envs/xarm7_ik.py), no keyboard.

Part 1 - IK alone: solve for a few target positions and check, with forward
kinematics, that the gripper would land on the target, pointing down.

Part 2 - in simulation, like teleoperation: the target moves by at most
2.5 cm per step at 10 steps/s (same as gym-hil's keyboard), the IK turns it
into 7 target angles sent to the position servos. Scripted pick sequence:
above the cube, down, close, lift, move sideways. Checks tracking error,
gripper tilt, contacts with the table, and that the cube is lifted.
Saves a video of the front camera to outputs/xarm7_ik/pick_test.mp4.

Usage: python scripts/check_ik.py
"""

import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.xarm7_ik import XArm7IK  # noqa: E402
from envs.xarm7_scene import build_model  # noqa: E402

OUT = ROOT / "outputs" / "xarm7_ik"
CONTROL_HZ = 10
STEP_SIZE = 0.025  # metres per control step, same as gym-hil (DEFAULT_EE_STEP_SIZE)
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 255.0


def tilt_deg(data: mujoco.MjData, site_id: int) -> float:
    """Angle between the gripper axis and the vertical (0 = pointing straight down)."""
    z_axis = data.site_xmat[site_id].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(-z_axis[2], -1.0, 1.0))))


def table_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> int:
    """Number of contacts between the robot and the table."""
    table = model.geom("table").id
    count = 0
    for c in data.contact[: data.ncon]:
        if table in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == table else c.geom1
            if model.body(model.geom_bodyid[other]).name not in ("world", "block"):
                count += 1
    return count


def part1_ik_only(model: mujoco.MjModel) -> list[str]:
    print("Part 1 - IK alone (no physics)")
    ik = XArm7IK(model)
    home_pos, home_quat = ik.forward(ik.q_home)
    problems = []
    targets = [(0.40, 0.00, 0.10), (0.40, 0.00, 0.01), (0.55, 0.20, 0.15), (0.25, -0.25, 0.30), (0.60, 0.00, 0.05)]
    for target in targets:
        target = np.array(target)
        start = time.perf_counter()
        q = ik.solve(target, home_quat, ik.q_home)
        ms = (time.perf_counter() - start) * 1000
        pos, quat = ik.forward(q)
        pos_err = np.linalg.norm(pos - target) * 1000
        ori_err = np.degrees(np.linalg.norm(ik_orientation_error(home_quat, quat)))
        print(f"  target {target}: position error {pos_err:.2f} mm, orientation error {ori_err:.2f} deg, {ms:.1f} ms")
        if pos_err > 1.0 or ori_err > 1.0:
            problems.append(f"IK does not reach {target}")
    return problems


def ik_orientation_error(a, b):
    from envs.xarm7_ik import orientation_error

    return orientation_error(a, b)


def part2_pick_in_simulation(model: mujoco.MjModel) -> list[str]:
    print("Part 2 - scripted pick in simulation (teleoperation-like steps)")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    ik = XArm7IK(model)
    arm_ctrl = np.array([model.actuator(f"act{i}").id for i in range(1, 8)])
    gripper_ctrl = model.actuator("gripper").id
    site = model.site("link_tcp").id
    substeps = int(round(1.0 / CONTROL_HZ / model.opt.timestep))

    _, home_quat = ik.forward(ik.q_home)
    target = data.site_xpos[site].copy()
    q_cmd = ik.q_home.copy()
    cube_start_z = data.sensor("block_pos").data[2]

    # (waypoint, gripper command, label)
    sequence = [
        ((0.40, 0.00, 0.10), GRIPPER_OPEN, "above the cube"),
        ((0.40, 0.00, 0.01), GRIPPER_OPEN, "down around the cube"),
        ((0.40, 0.00, 0.01), GRIPPER_CLOSED, "close the gripper"),
        ((0.40, 0.00, 0.20), GRIPPER_CLOSED, "lift"),
        ((0.45, 0.15, 0.20), GRIPPER_CLOSED, "move sideways"),
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=256, width=256)
    frames = []
    max_track_err, max_tilt, max_contacts = 0.0, 0.0, 0
    problems = []

    for waypoint, gripper, label in sequence:
        waypoint = np.array(waypoint)
        # Like the keyboard: move the target by at most STEP_SIZE per step,
        # then hold 5 extra steps (0.5 s) to let the robot settle.
        steps = int(np.ceil(np.max(np.abs(waypoint - target)) / STEP_SIZE)) + 5
        for _ in range(steps):
            target = target + np.clip(waypoint - target, -STEP_SIZE, STEP_SIZE)
            q_cmd = ik.solve(target, home_quat, q_cmd)
            data.ctrl[arm_ctrl] = q_cmd
            data.ctrl[gripper_ctrl] = gripper
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            max_tilt = max(max_tilt, tilt_deg(data, site))
            max_contacts = max(max_contacts, table_contacts(model, data))
            renderer.update_scene(data, camera="front")
            frames.append(renderer.render())
        err = np.linalg.norm(data.site_xpos[site] - target) * 1000
        max_track_err = max(max_track_err, err)
        cube_z = data.sensor("block_pos").data[2]
        print(f"  {label:<22} gripper tip error {err:5.1f} mm | tilt {tilt_deg(data, site):4.1f} deg | cube z {cube_z:.3f} m")

    renderer.close()
    imageio.mimsave(OUT / "pick_test.mp4", frames, fps=CONTROL_HZ, macro_block_size=1)

    lift = data.sensor("block_pos").data[2] - cube_start_z
    print(f"  max tracking error after settling: {max_track_err:.1f} mm")
    print(f"  max tilt during the motion       : {max_tilt:.1f} deg")
    print(f"  robot-table contacts (max)       : {max_contacts}")
    print(f"  cube lifted by                   : {lift * 100:.1f} cm")
    print(f"  video: {OUT / 'pick_test.mp4'}")

    if not np.all(np.isfinite(data.qpos)):
        problems.append("numerical explosion")
    if max_track_err > 5.0:
        problems.append(f"tracking error too large ({max_track_err:.1f} mm)")
    if max_tilt > 5.0:
        problems.append(f"gripper tilts too much ({max_tilt:.1f} deg)")
    if max_contacts:
        problems.append("robot touches the table")
    if lift < 0.10:
        problems.append(f"cube not lifted by 10 cm (only {lift * 100:.1f} cm)")
    return problems


def main() -> None:
    model = build_model()
    problems = part1_ik_only(model) + part2_pick_in_simulation(model)
    if problems:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(problems))
    print("OK: IK controller works")


if __name__ == "__main__":
    main()
