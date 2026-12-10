"""Record teleoperation demonstrations with LeRobot.

Thin wrapper around LeRobot's recorder (lerobot.rl.gym_manipulator). Before
running the LeRobot recorder unchanged, with the same command-line arguments, it:
  1. registers the CookBot environments (see envs/__init__.py);
  2. if the dataset folder already exists (e.g. a failed previous attempt),
     moves it to data/archive/<name>_<date-time>/ instead of crashing.
     Nothing is ever deleted.

Usage:
  python scripts/record.py --config_path configs/record_panda_keyboard.json
"""

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Make the repository root importable, so that `import envs` works.
sys.path.insert(0, str(ROOT))

from envs import register_envs  # noqa: E402
from lerobot.rl.gym_manipulator import main  # noqa: E402


def _cli_value(name: str) -> str | None:
    """Return the value of `--name=value` or `--name value` in sys.argv."""
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg.startswith(f"--{name}="):
            return arg.split("=", 1)[1]
        if arg == f"--{name}" and i + 1 < len(args):
            return args[i + 1]
    return None


def dataset_root() -> Path | None:
    """Dataset folder, from --dataset.root or else from the JSON config."""
    root = _cli_value("dataset.root")
    if root is None:
        config_path = _cli_value("config_path")
        if config_path is None:
            return None
        root = json.loads(Path(config_path).read_text())["dataset"].get("root")
    return Path(root) if root else None


def archive_existing(root: Path) -> None:
    """Move an existing dataset folder to data/archive/ (never delete it)."""
    if not root.exists():
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = ROOT / "data" / "archive" / f"{root.name}_{stamp}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root), str(target))
    print(f"Existing dataset folder moved to {target}", flush=True)


if __name__ == "__main__":
    root = dataset_root()
    if root is not None:
        archive_existing(root)
    register_envs()
    main()
