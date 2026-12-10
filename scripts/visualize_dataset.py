"""Export one easy-to-watch video per episode of a local LeRobot dataset.

The dataset videos are small (128x128), AV1-encoded (not readable by every
player) and all episodes are concatenated in one file. This script writes,
for each episode, an H.264 mp4 with all cameras side by side, upscaled,
to outputs/<dataset_name>/episode_<i>.mp4.

Usage:
  python scripts/visualize_dataset.py --root data/panda_pick_cube
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from lerobot.datasets import LeRobotDataset

ROOT = Path(__file__).resolve().parents[1]
UPSCALE = 4  # 128 px -> 512 px


def to_uint8_image(tensor) -> np.ndarray:
    """Convert a (C, H, W) float image in [0, 1] to (H, W, C) uint8."""
    array = np.transpose(tensor.numpy(), (1, 2, 0))
    return (np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="Local dataset folder, e.g. data/panda_pick_cube")
    parser.add_argument("--repo-id", default=None, help="Dataset id (defaults to cookbot/<folder name>)")
    args = parser.parse_args()

    root = Path(args.root)
    dataset = LeRobotDataset(args.repo_id or f"cookbot/{root.name}", root=root)
    camera_keys = [k for k, s in dataset.features.items() if s["dtype"] in ("video", "image")]
    episode_index = np.array(dataset.hf_dataset["episode_index"])

    out_dir = ROOT / "outputs" / root.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cameras: {', '.join(k.split('.')[-1] for k in camera_keys)} (left to right)")

    for ep in np.unique(episode_index):
        path = out_dir / f"episode_{ep}.mp4"
        with imageio.get_writer(path, fps=dataset.fps, codec="libx264", macro_block_size=1) as writer:
            for idx in np.where(episode_index == ep)[0]:
                item = dataset[int(idx)]
                frame = np.concatenate([to_uint8_image(item[k]) for k in camera_keys], axis=1)
                # Nearest-neighbour upscale so the small images are visible.
                frame = frame.repeat(UPSCALE, axis=0).repeat(UPSCALE, axis=1)
                writer.append_data(frame)
        print(f"Episode {ep}: {path}")


if __name__ == "__main__":
    main()
