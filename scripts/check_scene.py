"""Sanity check of the xArm7 pick-cube scene (envs/xarm7_scene.py).

Builds the scene, starts from the "home" keyframe, simulates a few seconds
holding the home pose, then checks:
  - no numerical explosion (all values finite);
  - the robot holds its pose;
  - the cube stays still on the table (no falling through, no jump);
  - the robot does not touch the table or the cube at home.
Saves renders to outputs/xarm7_scene/: overview, front camera, wrist camera.

Usage: python scripts/check_scene.py
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.xarm7_scene import build_model  # noqa: E402

OUT = ROOT / "outputs" / "xarm7_scene"
SIM_SECONDS = 3.0
RENDER_SIZE = 256


def robot_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> list[str]:
    """Contacts between the robot and the table / pedestal / cube."""
    world_geoms = {"table", "pedestal", "block", "floor"}
    found = []
    for contact in data.contact[: data.ncon]:
        names = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
        bodies = {model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)}
        # Ignore the pedestal touching the robot base it supports.
        if names & world_geoms and not bodies <= {"world", "block"} and "link_base" not in bodies:
            found.append(" / ".join(sorted(bodies)))
    return found


def main() -> None:
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    print(f"Bodies: {model.nbody}, joints: {model.njnt}, actuators: {model.nu}")
    print(f"Cameras: {[model.camera(i).name for i in range(model.ncam)]}")
    tcp_start = data.site("link_tcp").xpos.copy()
    block_start = data.sensor("block_pos").data.copy()
    print(f"Gripper tip (link_tcp) at home: {tcp_start.round(3)}")
    print(f"Cube at start: {block_start.round(3)}")

    for _ in range(int(SIM_SECONDS / model.opt.timestep)):
        mujoco.mj_step(model, data)

    tcp_end = data.site("link_tcp").xpos
    block_end = data.sensor("block_pos").data
    tcp_drift = np.linalg.norm(tcp_end - tcp_start)
    block_move = np.linalg.norm(block_end - block_start)
    contacts = robot_contacts(model, data)
    print(f"After {SIM_SECONDS} s:")
    print(f"  gripper tip drift : {tcp_drift * 1000:.1f} mm")
    print(f"  cube displacement : {block_move * 1000:.1f} mm (cube height {block_end[2]:.3f} m)")
    print(f"  robot contacts with table/cube: {contacts or 'none'}")

    problems = []
    if not np.all(np.isfinite(data.qpos)):
        problems.append("non-finite state (numerical explosion)")
    if tcp_drift > 0.01:
        problems.append(f"robot sags: gripper tip moved {tcp_drift * 1000:.1f} mm")
    if block_move > 0.005:
        problems.append(f"cube moved {block_move * 1000:.1f} mm while nothing touches it")
    if contacts:
        problems.append(f"robot touches the scene at home: {contacts}")

    # Renders: free overview camera, then the two recording cameras.
    OUT.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=RENDER_SIZE * 2, width=RENDER_SIZE * 2) as renderer:
        overview = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, overview)
        overview.lookat[:] = [0.25, 0.0, 0.2]
        overview.distance, overview.azimuth, overview.elevation = 1.8, 140, -25
        renderer.update_scene(data, camera=overview)
        Image.fromarray(renderer.render()).save(OUT / "overview.png")
    with mujoco.Renderer(model, height=RENDER_SIZE, width=RENDER_SIZE) as renderer:
        for cam in ("front", "wrist"):
            renderer.update_scene(data, camera=cam)
            Image.fromarray(renderer.render()).save(OUT / f"{cam}.png")
    print(f"Renders saved to {OUT}")

    if problems:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(problems))
    print("OK: scene is stable")


if __name__ == "__main__":
    main()
