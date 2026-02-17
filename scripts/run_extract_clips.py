from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from feeding_vultures.pipeline.clips import split_video_into_clips
from feeding_vultures.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split video into fixed-duration clips")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "clips.yaml"),
        help="Path to YAML config",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    summary = split_video_into_clips(config)
    print("Clip extraction complete")
    print(f"Clips written: {summary['clips_written']}")
    print(f"Manifest: {summary['manifest_csv']}")


if __name__ == "__main__":
    main()
