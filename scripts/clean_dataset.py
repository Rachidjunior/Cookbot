"""Make a clean copy of a recorded dataset, ready for training a VLA.

LeRobot's recorder (lerobot.rl.gym_manipulator) is made for reinforcement
learning: it always saves reward columns and never names the state values.
This script writes a NEW dataset (the recorded one is never modified) where:
  1. failed episodes are removed, and listed with the reason in
     cleaning_report.json, so rejections are traced. Rejected: episodes that
     ended without success (no reward 1: Esc, timeout, cube pushed away) and
     episodes shorter than --min-frames (pressing Enter also gives reward 1,
     so a 4-frame "success" is an accidental key press, not a demonstration);
  2. the reinforcement learning columns are removed: next.reward, next.done,
     complementary_info.discrete_penalty (a VLA does not use them);
  3. the 18 values of observation.state get names, and robot_type is set,
     so the dataset documents itself.

Usage:
  python scripts/clean_dataset.py --root data/xarm7_pick_cube
  -> writes data/xarm7_pick_cube_clean/
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, remove_feature

# Columns added by the recorder for reinforcement learning.
RL_COLUMNS = ["next.reward", "next.done", "complementary_info.discrete_penalty"]

# Order of the 18 values, as built by get_robot_state() in envs/xarm7_pick_env.py
# (same order as gym-hil's Panda environment).
STATE_NAMES = (
    [f"joint{i}_pos" for i in range(1, 8)]  # joint angles (rad)
    + [f"joint{i}_vel" for i in range(1, 8)]  # joint velocities (rad/s)
    + ["gripper_cmd"]  # gripper command, 0 = open, 255 = closed
    + ["tcp_x", "tcp_y", "tcp_z"]  # gripper tip position in the table frame (m)
)


def rejection_reasons(root: Path, min_frames: int) -> dict[int, str | None]:
    """For each episode: why it is rejected, or None if it is kept."""
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").glob("*/*.parquet")))
    reasons = {}
    for ep, episode in frames.groupby("episode_index"):
        if episode["next.reward"].max() < 1.0:
            reasons[int(ep)] = "failure: ended without success"
        elif len(episode) < min_frames:
            reasons[int(ep)] = f"too short: {len(episode)} frames < {min_frames}"
        else:
            reasons[int(ep)] = None
    return reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="Recorded dataset, e.g. data/xarm7_pick_cube")
    parser.add_argument("--output", default=None, help="Clean dataset folder (default: <root>_clean)")
    parser.add_argument("--robot-type", default="xarm7", help="Value of robot_type (default: xarm7)")
    parser.add_argument("--min-frames", type=int, default=10, help="Shorter episodes are rejected (default: 10 = 1 s)")
    parser.add_argument("--keep-failures", action="store_true", help="Keep all episodes")
    args = parser.parse_args()

    src_root = Path(args.root)
    out_root = Path(args.output) if args.output else src_root.with_name(src_root.name + "_clean")
    tmp_root = out_root.with_name(out_root.name + "_tmp")
    if out_root.exists():
        raise SystemExit(f"{out_root} already exists: move or rename it first (nothing is deleted).")
    repo_id = f"cookbot/{out_root.name}"
    dataset = LeRobotDataset(f"cookbot/{src_root.name}", root=src_root)

    missing = [c for c in RL_COLUMNS if c not in dataset.meta.features]
    if missing:
        raise SystemExit(f"Not a raw recording (missing {missing}): already cleaned?")
    if dataset.meta.features["observation.state"]["shape"][0] != len(STATE_NAMES):
        raise SystemExit("observation.state does not have 18 values: STATE_NAMES must be updated.")

    # 1. Remove failed episodes (into a temporary copy).
    reasons = rejection_reasons(src_root, args.min_frames)
    removed = {} if args.keep_failures else {ep: why for ep, why in reasons.items() if why}
    if len(removed) == len(reasons):
        raise SystemExit("Every episode would be rejected: nothing to keep.")
    if removed:
        dataset = delete_episodes(dataset, list(removed), output_dir=tmp_root, repo_id=repo_id)

    # 2. Remove the reinforcement learning columns (copy into the output folder).
    remove_feature(dataset, RL_COLUMNS, output_dir=out_root, repo_id=repo_id)
    if tmp_root.exists():
        shutil.rmtree(tmp_root)  # temporary copy made by this script only

    # 3. Name the state values and set the robot type.
    info_path = out_root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["robot_type"] = args.robot_type
    info["features"]["observation.state"]["names"] = STATE_NAMES
    info_path.write_text(json.dumps(info, indent=4), encoding="utf-8")

    # Report: what was done, and which episodes were rejected (and why).
    report = {
        "source": str(src_root),
        "date": datetime.now().isoformat(timespec="seconds"),
        "episodes_in_source": len(reasons),
        "episodes_kept": len(reasons) - len(removed),
        "rejected_episodes": [{"source_episode_index": ep, "reason": why} for ep, why in removed.items()],
        "removed_columns": RL_COLUMNS,
        "robot_type": args.robot_type,
    }
    (out_root / "cleaning_report.json").write_text(json.dumps(report, indent=4), encoding="utf-8")

    # Check: the clean dataset loads with LeRobot.
    clean = LeRobotDataset(repo_id, root=out_root)
    print(f"Source        : {src_root} ({len(reasons)} episodes)")
    print("Rejected      :", "none" if not removed else "")
    for ep, why in removed.items():
        print(f"  episode {ep}: {why}")
    print(f"Clean dataset : {out_root} ({clean.num_episodes} episodes, {clean.num_frames} frames)")
    print(f"Columns       : {list(clean.features)}")
    print(f"robot_type    : {clean.meta.robot_type}")
    print(f"Frame 0 task  : {clean[0]['task']!r}")
    print("OK: clean dataset written and reloaded")


if __name__ == "__main__":
    main()
