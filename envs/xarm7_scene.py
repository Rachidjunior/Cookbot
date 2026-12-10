"""Build the xArm7 pick-cube scene.

The official Menagerie xArm7 model is loaded unchanged and attached, with
MjSpec, onto the pedestal of scenes/pick_cube.xml (table, cube, front
camera, lights). The Menagerie file is never edited; when building the
scene we only:
  - add a "wrist" camera on the gripper base (the Menagerie model has none);
  - enable gravity compensation on the robot bodies. The real xArm7
    controller compensates the arm's weight internally; without it, the
    simulated position servos sag about 1 cm below their target.

Usage (opens the interactive viewer):
  python -m envs.xarm7_scene
"""

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "third_party" / "mujoco_menagerie" / "ufactory_xarm7" / "xarm7.xml"
SCENE_XML = ROOT / "scenes" / "pick_cube.xml"

# Wrist camera, in the frame of the gripper base (its z axis points from the
# wrist towards the fingertips; the fingers close along y). The camera sits
# 7 cm to the side of the gripper and looks along the gripper axis, slightly
# inwards, so that the fingertips are at the bottom of the image and what lies
# below the gripper is in the centre. ASSUMPTION: the real mount position is
# not known yet, to be aligned with the lab platform later.
WRIST_CAM_POS = np.array([0.07, 0.0, 0.07])
WRIST_CAM_TARGET = np.array([0.0, 0.0, 0.45])
WRIST_CAM_FOVY = 60.0


def _look_at_quat(pos: np.ndarray, target: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Quaternion of a MuJoCo camera at `pos` looking at `target`.

    A MuJoCo camera looks along its own -z axis; its x axis is the image
    "right" direction and its y axis the image "up" direction.
    """
    z_axis = pos - target  # camera looks along -z, so z points away from the target
    z_axis /= np.linalg.norm(z_axis)
    x_axis = right - np.dot(right, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.column_stack([x_axis, y_axis, z_axis])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    return quat


def build_spec() -> mujoco.MjSpec:
    """Return the scene as an editable MjSpec (robot attached, wrist camera added)."""
    scene = mujoco.MjSpec.from_file(str(SCENE_XML))
    robot = mujoco.MjSpec.from_file(str(ROBOT_XML))

    # Gravity compensation, like the real xArm7 controller (see module docstring).
    for body in robot.bodies:
        body.gravcomp = 1.0

    # Add the wrist camera to the robot before attaching it.
    gripper_base = robot.body("xarm_gripper_base_link")
    gripper_base.add_camera(
        name="wrist",
        pos=WRIST_CAM_POS,
        quat=_look_at_quat(WRIST_CAM_POS, WRIST_CAM_TARGET, right=np.array([0.0, 1.0, 0.0])),
        fovy=WRIST_CAM_FOVY,
    )

    # Attach the robot at the world origin: its own base is already 12 cm high,
    # i.e. on top of the pedestal. Empty prefix/suffix keep Menagerie's names
    # (joint1..7, act1..7, gripper, link_tcp, keyframe "home").
    mount = scene.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    mount.attach_body(robot.body("link_base"), "", "")
    return scene


def build_model() -> mujoco.MjModel:
    """Compile the scene into a MuJoCo model."""
    return build_spec().compile()


if __name__ == "__main__":
    import mujoco.viewer

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.viewer.launch(model, data)
