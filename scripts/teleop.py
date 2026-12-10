"""Keyboard teleoperation of a pick-cube scene, without recording.

Opens a MuJoCo viewer window and lets you drive the arm with the keyboard,
to get familiar with the controls before recording demonstrations.

Controls (checked in gym_hil/wrappers/intervention_utils.py; the help text
gym-hil prints is wrong about Backspace and ESC):
  Space        : start / stop intervention (you must press it to take control)
  Up / Down    : move forward / backward (X axis)
  Left / Right : move left / right (Y axis)
  Shift / Shift_R : move down / up (Z axis), while the key is held
  Ctrl_R / Ctrl_L : close / open the gripper (gym-hil names them the other
                    way round, but Ctrl_R sends +1 on the gripper command,
                    which closes it)
  Enter        : end episode as SUCCESS
  Esc          : end episode as FAILURE (it does not quit)
  (R is listed by gym-hil but does nothing with the keyboard)
  Ctrl+C in the terminal : quit

Usage:
  python scripts/teleop.py                 # xArm7 (default)
  python scripts/teleop.py --robot panda   # gym-hil's Panda
"""

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import gym_hil  # noqa: F401  (registers the gym_hil/* environments)
import numpy as np

# Make the repository root importable, so that `import envs` works.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs import RECORD_FPS, register_envs  # noqa: E402

CONTROL_HZ = RECORD_FPS  # same control frequency as recording
ENV_IDS = {
    "xarm7": "gym_hil/XArm7PickCubeKeyboard-v0",
    "panda": "gym_hil/PandaPickCubeKeyboardLong-v0",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyboard teleoperation, no recording.")
    parser.add_argument("--robot", choices=sorted(ENV_IDS), default="xarm7")
    args = parser.parse_args()

    register_envs()
    # Same environment as recording (30 s episodes).
    env = gym.make(ENV_IDS[args.robot], image_obs=True)
    env.reset(seed=0)
    # Neutral action: no movement, gripper unchanged (1 = stay; 0 would open it).
    # The keyboard wrapper replaces it when intervention is on.
    idle_action = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    episode, step = 0, 0
    try:
        while True:
            start = time.perf_counter()
            _, reward, terminated, truncated, info = env.step(idle_action)
            step += 1
            if terminated or truncated:
                print(f"Episode {episode} ended after {step} steps, reward={reward:.2f}")
                episode, step = episode + 1, 0
                env.reset()
            # Keep a fixed control rate.
            time.sleep(max(0.0, 1.0 / CONTROL_HZ - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
