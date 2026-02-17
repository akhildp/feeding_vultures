from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from feeding_vultures.pipeline.extraction import run_frame_extraction
from feeding_vultures.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract YOLO-ready frames and empty labels")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "extraction.yaml"),
        help="Path to YAML config",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    summary = run_frame_extraction(config)
    print("Frame extraction complete")
    print(f"Extracted frames: {summary['frames_extracted']}")
    print(f"Manifest: {summary['manifest_path']}")


if __name__ == "__main__":
    main()
