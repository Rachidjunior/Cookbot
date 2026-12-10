"""Reload a local LeRobot dataset and check that it is usable.

Checks:
  - the dataset loads with LeRobotDataset;
  - each episode has frames, and timestamps advance by exactly 1/fps;
  - every frame has a task (language instruction).
Then saves the first and last image of episode 0 for each camera in
outputs/<dataset_name>/, so you can look at what was recorded.

Usage:
  python scripts/check_dataset.py --root data/panda_pick_cube
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.datasets import LeRobotDataset

ROOT = Path(__file__).resolve().parents[1]


def to_uint8_image(tensor) -> np.ndarray:
    """Convert a (C, H, W) float image in [0, 1] to (H, W, C) uint8."""
    array = tensor.numpy()
    array = np.transpose(array, (1, 2, 0))
    return (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="Local dataset folder, e.g. data/panda_pick_cube")
    parser.add_argument("--repo-id", default=None, help="Dataset id (defaults to cookbot/<folder name>)")
    args = parser.parse_args()

    root = Path(args.root)
    repo_id = args.repo_id or f"cookbot/{root.name}"
    dataset = LeRobotDataset(repo_id, root=root)

    print(f"Dataset   : {repo_id} ({root})")
    print(f"Episodes  : {dataset.num_episodes}")
    print(f"Frames    : {dataset.num_frames}")
    print(f"FPS       : {dataset.fps}")
    print("Features  :")
    for name, spec in dataset.features.items():
        print(f"  {name:<40} {spec['dtype']:<8} {tuple(spec['shape'])}")

    camera_keys = [k for k, s in dataset.features.items() if s["dtype"] in ("video", "image")]
    frame_period = 1.0 / dataset.fps
    problems = []

    episode_index = np.array(dataset.hf_dataset["episode_index"])
    timestamps = np.array(dataset.hf_dataset["timestamp"])
    tasks = dataset.hf_dataset["task_index"]
    print("Per episode:")
    for ep in np.unique(episode_index):
        ts = timestamps[episode_index == ep]
        steps = np.diff(ts)
        regular = len(steps) == 0 or np.allclose(steps, frame_period, atol=1e-4)
        print(f"  episode {ep}: {len(ts)} frames, {ts[-1]:.1f} s, regular timestamps: {regular}")
        if len(ts) == 0:
            problems.append(f"episode {ep} is empty")
        if not regular:
            problems.append(f"episode {ep} has irregular timestamps")
    if any(t is None for t in tasks):
        problems.append("some frames have no task")

    # Save first and last image of episode 0 for each camera.
    out_dir = ROOT / "outputs" / root.name
    out_dir.mkdir(parents=True, exist_ok=True)
    first = 0
    last = int(np.sum(episode_index == episode_index[0])) - 1
    for idx, tag in [(first, "first"), (last, "last")]:
        item = dataset[idx]
        for key in camera_keys:
            name = key.split(".")[-1]
            Image.fromarray(to_uint8_image(item[key])).save(out_dir / f"ep0_{tag}_{name}.png")
    print(f"Sample images saved to {out_dir}")
    print(f"Task of frame 0: {dataset[0]['task']!r}")

    if problems:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(problems))
    print("OK: dataset is loadable and consistent")


if __name__ == "__main__":
    main()
