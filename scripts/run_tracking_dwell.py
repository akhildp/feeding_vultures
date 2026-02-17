from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from feeding_vultures.pipeline.tracking import run_tracking_and_dwell
from feeding_vultures.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tracking and estimate per-track dwell time")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "tracking.yaml"),
        help="Path to YAML config",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    summary = run_tracking_and_dwell(config)
    print("Tracking run complete")
    print(f"Unique track IDs: {summary['unique_track_ids']}")
    print(f"Dwell CSV: {summary['dwell_csv']}")


if __name__ == "__main__":
    main()
