"""Sanity check of the Menagerie xArm7 model.

Loads the scene, lists joints and actuators, simulates a few seconds
holding the home pose, checks for numerical instability and saves an
off-screen render to outputs/xarm7_check.png.

Usage: python scripts/check_xarm7.py
"""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "third_party" / "mujoco_menagerie" / "ufactory_xarm7" / "scene.xml"
OUT = ROOT / "outputs" / "xarm7_check.png"
SIM_SECONDS = 3.0


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    print(f"Timestep: {model.opt.timestep} s")
    print(f"Joints ({model.njnt}):")
    for j in range(model.njnt):
        lo, hi = model.jnt_range[j]
        print(f"  {model.joint(j).name:<20} range=[{lo:+.2f}, {hi:+.2f}]")
    print(f"Actuators ({model.nu}):")
    for a in range(model.nu):
        print(f"  {model.actuator(a).name:<20} ctrlrange={model.actuator_ctrlrange[a]}")

    # Start from the "home" keyframe if the model defines one.
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        print(f"Reset to keyframe '{model.key(0).name}'")

    # Hold the initial pose: position actuators track their current ctrl.
    start_qpos = data.qpos.copy()
    n_steps = int(SIM_SECONDS / model.opt.timestep)
    for _ in range(n_steps):
        mujoco.mj_step(model, data)

    drift = np.max(np.abs(data.qpos - start_qpos))
    finite = np.all(np.isfinite(data.qpos))
    print(f"Simulated {SIM_SECONDS} s ({n_steps} steps)")
    print(f"Max joint drift: {drift:.4f} rad | all finite: {finite}")
    if not finite or drift > 0.1:
        raise SystemExit("UNSTABLE: robot did not hold its pose")

    # Off-screen render with the default free camera, looking at the arm.
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [0.2, 0.0, 0.4]
    cam.distance, cam.azimuth, cam.elevation = 1.6, 135, -20
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=cam)
        image = renderer.render()
    OUT.parent.mkdir(exist_ok=True)
    Image.fromarray(image).save(OUT)
    print(f"Render saved to {OUT}")


if __name__ == "__main__":
    main()
