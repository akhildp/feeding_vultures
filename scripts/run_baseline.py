from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from feeding_vultures.pipeline import run_baseline
from feeding_vultures.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline video pass for Feeding Vultures")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "baseline.yaml"),
        help="Path to YAML config",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    summary = run_baseline(config)
    print("Baseline run complete")
    print(f"Processed frames: {summary['frames_processed']}")
    print(f"Summary: {REPO_ROOT / 'outputs' / 'reports' / 'baseline_summary.json'}")


if __name__ == "__main__":
    main()
