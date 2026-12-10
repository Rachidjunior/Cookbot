"""Test the xArm7 keyboard environment (gym_hil/XArm7PickCubeKeyboard-v0), no keyboard.

The environment is created with the same arguments as LeRobot's recorder,
with gym-hil's wrappers, but without the viewer window. Then:
  1. checks that observations and actions have the same format as the
     Panda environment (so the LeRobot dataset format does not change);
  2. drives a scripted pick with the same 4 numbers the keyboard produces
     (dx, dy, dz in [-1, 1] and gripper 0 = open, 1 = stay, 2 = close),
     and checks that the episode ends with success when the cube is lifted;
  3. measures the speed (steps per second, with the 2 cameras).

Usage: python scripts/check_xarm7_env.py
"""

import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs import register_envs  # noqa: E402

STEP_SIZE = 0.025  # metres per keyboard step (gym-hil)
STAY, CLOSE = 1.0, 2.0


def action_towards(tcp: np.ndarray, waypoint: np.ndarray, gripper: float) -> np.ndarray:
    """Keyboard-like action: move towards waypoint by at most one step per axis."""
    delta = np.clip((waypoint - tcp) / STEP_SIZE, -1.0, 1.0)
    return np.array([*delta, gripper], dtype=np.float32)


def main() -> None:
    register_envs()
    env = gym.make(
        "gym_hil/XArm7PickCubeKeyboard-v0",
        image_obs=True,
        render_mode="human",
        use_gripper=True,
        gripper_penalty=-0.05,
        use_viewer=False,  # test only: no window
        reset_delay_seconds=0.0,
    )
    obs, _ = env.reset(seed=0)
    problems = []

    # 1. Format, compared with gym-hil's Panda environment.
    print("1. Format")
    print(f"  action space     : {env.action_space}")
    print(f"  agent_pos        : {obs['agent_pos'].shape}")
    print(f"  pixels           : { {k: v.shape for k, v in obs['pixels'].items()} }")
    print(f"  episode limit    : {env.spec.max_episode_steps} steps")
    if env.action_space.shape != (4,) or obs["agent_pos"].shape != (18,):
        problems.append("action or state shape differs from the Panda environment")
    if {k: v.shape for k, v in obs["pixels"].items()} != {"front": (128, 128, 3), "wrist": (128, 128, 3)}:
        problems.append("camera images differ from the Panda environment")

    # 2. Scripted pick with keyboard-like actions.
    print("2. Scripted pick")
    plan = [
        (np.array([0.40, 0.0, 0.01]), STAY, 18),  # go down around the cube
        (np.array([0.40, 0.0, 0.01]), CLOSE, 1),  # close the gripper (one key press)
        (np.array([0.40, 0.0, 0.01]), STAY, 4),  # wait for the fingers to close
        (np.array([0.40, 0.0, 0.30]), STAY, 15),  # lift
    ]
    steps, terminated, reward, success = 0, False, 0.0, False
    start = time.perf_counter()
    for waypoint, gripper, n in plan:
        for _ in range(n):
            tcp = obs["agent_pos"][-3:]
            obs, reward, terminated, truncated, info = env.step(action_towards(tcp, waypoint, gripper))
            steps += 1
            if terminated or truncated:
                success = bool(info.get("succeed", False))
                break
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - start
    print(f"  episode ended: {terminated}, success: {success}, reward: {reward}, after {steps} steps")
    print(f"  gripper command at the end: {obs['agent_pos'][14]:.0f} (255 = closed)")
    if not (terminated and success):
        problems.append("the scripted pick did not end with success")

    # 3. Speed.
    print("3. Speed")
    print(f"  {steps / elapsed:.1f} steps/s with 2 cameras (recording needs 10 steps/s)")
    env.close()

    if problems:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(problems))
    print("OK: xArm7 environment works with gym-hil's wrappers")


if __name__ == "__main__":
    main()
