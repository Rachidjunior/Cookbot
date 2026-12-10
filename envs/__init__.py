"""CookBot gym environments.

Registered environments (see register_envs):
  - gym_hil/PandaPickCubeKeyboardLong-v0: gym-hil's Panda keyboard env, fixed;
  - gym_hil/XArm7PickCubeKeyboard-v0: our xArm7 env (envs/xarm7_pick_env.py)
    with the same gym-hil keyboard/viewer wrappers and the same fixes.

We register our own copy of gym-hil's keyboard environment to fix two
problems of gym-hil 0.1.14 without modifying its code:

1. Its time limit is hard-coded to 100 steps (10 s at 10 fps), too short
   for a beginner. LeRobot's config cannot raise it.
2. A key press on Enter/Esc made while the previous episode is being saved
   or reset is kept in memory and immediately ends the next episode after
   one frame. We clear it at each reset.
"""

import gymnasium as gym
from gymnasium.envs.registration import register, registry
from gym_hil.wrappers.factory import make_env, wrap_env

# Episode length limit, in seconds, for teleoperation recording.
EPISODE_SECONDS = 30
# Must match "env.fps" in the recording config (configs/*.json).
RECORD_FPS = 10


def _find_controller(env: gym.Env):
    """Walk down the wrapper stack to find gym-hil's input controller."""
    while env is not None:
        if hasattr(env, "controller"):
            return env.controller
        env = getattr(env, "env", None)
    return None


class ClearStaleEndKeysOnReset(gym.Wrapper):
    """Forget Enter/Esc presses made between two episodes and announce the new one."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._episode = 0

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        controller = _find_controller(self.env)
        if controller is not None:
            # Keys pressed during saving/reset must not end the new episode.
            controller.episode_end_status = None
        print(
            f"\n=== Episode {self._episode} started: press SPACE to take control, "
            f"ENTER when done (success), ESC if failed. Max {EPISODE_SECONDS} s. ===\n",
            flush=True,
        )
        self._episode += 1
        return result


def make_keyboard_env(**kwargs) -> gym.Env:
    """gym-hil's keyboard pick-cube environment with the fixes above."""
    settings = {
        "env_id": "gym_hil/PandaPickCubeBase-v0",
        "use_viewer": True,
        "gripper_penalty": -0.05,
        "use_inputs_control": True,
    }
    settings.update(kwargs)
    return ClearStaleEndKeysOnReset(make_env(**settings))


def make_xarm7_keyboard_env(
    use_viewer: bool = True,
    use_gripper: bool = True,
    gripper_penalty: float = -0.05,
    reset_delay_seconds: float = 1.0,
    **env_kwargs,
) -> gym.Env:
    """xArm7 pick-cube environment with gym-hil's keyboard, viewer and gripper wrappers.

    env_kwargs (e.g. image_obs, render_mode, random_block_position) go to
    XArm7PickCubeEnv; the other arguments configure gym-hil's wrappers,
    exactly as for the Panda keyboard environment.
    """
    from envs.xarm7_pick_env import XArm7PickCubeEnv  # imported here: builds MuJoCo models

    env = wrap_env(
        XArm7PickCubeEnv(**env_kwargs),
        use_viewer=use_viewer,
        use_gamepad=False,
        use_gripper=use_gripper,
        use_inputs_control=True,
        gripper_penalty=gripper_penalty,
        reset_delay_seconds=reset_delay_seconds,
    )
    return ClearStaleEndKeysOnReset(env)


def register_envs() -> None:
    """Register CookBot environments (safe to call several times).

    The ids start with "gym_hil/" because LeRobot's recorder builds the id as
    "gym_hil/<task>" from the config.
    """
    entry_points = {
        "gym_hil/PandaPickCubeKeyboardLong-v0": "envs:make_keyboard_env",
        "gym_hil/XArm7PickCubeKeyboard-v0": "envs:make_xarm7_keyboard_env",
    }
    for env_id, entry_point in entry_points.items():
        if env_id not in registry:
            register(id=env_id, entry_point=entry_point, max_episode_steps=EPISODE_SECONDS * RECORD_FPS)
