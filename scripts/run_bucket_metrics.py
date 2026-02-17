from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BUCKET_TO_COUNT = {
    "none": 0,
    "one": 1,
    "few": 2,
    "many": 3,
}


def predicted_bucket(live_count: int) -> str:
    if live_count <= 0:
        return "none"
    if live_count == 1:
        return "one"
    if 2 <= live_count <= 4:
        return "few"
    return "many"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute bucket-wise metrics from tracking output")
    parser.add_argument(
        "--frame-bucket-manifest",
        type=str,
        default="data/interim/frame_buckets/frame_bucket_manifest.csv",
        help="CSV with columns: frame_index,bucket",
    )
    parser.add_argument(
        "--tracks",
        type=str,
        default="outputs/reports/tracks_per_frame.csv",
        help="Per-frame tracking CSV",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="outputs/reports/bucket_metrics.csv",
        help="Output CSV for per-frame bucket comparisons",
    )
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="outputs/reports/bucket_metrics_summary.csv",
        help="Output CSV for aggregate metrics",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(Path(args.frame_bucket_manifest))
    tracks = pd.read_csv(Path(args.tracks))

    required_manifest = {"frame_index", "bucket"}
    required_tracks = {"frame_index", "track_id"}
    if not required_manifest.issubset(set(manifest.columns)):
        raise ValueError(f"Manifest needs columns: {sorted(required_manifest)}")
    if not required_tracks.issubset(set(tracks.columns)):
        raise ValueError(f"Tracks need columns: {sorted(required_tracks)}")

    counts = (
        tracks[tracks["track_id"] >= 0]
        .groupby("frame_index", as_index=False)["track_id"]
        .nunique()
        .rename(columns={"track_id": "pred_live_count"})
    )

    merged = manifest[["frame_index", "bucket"]].copy()
    merged = merged.merge(counts, on="frame_index", how="left")
    merged["pred_live_count"] = merged["pred_live_count"].fillna(0).astype(int)
    merged["pred_bucket"] = merged["pred_live_count"].apply(predicted_bucket)
    merged["correct_bucket"] = merged["bucket"] == merged["pred_bucket"]

    merged["target_min"] = merged["bucket"].map({"none": 0, "one": 1, "few": 2, "many": 5})
    merged["target_max"] = merged["bucket"].map({"none": 0, "one": 1, "few": 4, "many": 9999})
    merged["count_in_range"] = (
        (merged["pred_live_count"] >= merged["target_min"]) & (merged["pred_live_count"] <= merged["target_max"])
    )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)

    bucket_summary = (
        merged.groupby("bucket", as_index=False)
        .agg(
            frames=("frame_index", "count"),
            mean_pred_live_count=("pred_live_count", "mean"),
            exact_bucket_accuracy=("correct_bucket", "mean"),
            in_range_accuracy=("count_in_range", "mean"),
        )
        .sort_values(by="bucket")
    )

    overall = pd.DataFrame(
        [
            {
                "bucket": "overall",
                "frames": int(len(merged)),
                "mean_pred_live_count": float(merged["pred_live_count"].mean()),
                "exact_bucket_accuracy": float(merged["correct_bucket"].mean()),
                "in_range_accuracy": float(merged["count_in_range"].mean()),
            }
        ]
    )

    summary = pd.concat([bucket_summary, overall], ignore_index=True)
    summary.to_csv(Path(args.summary_csv), index=False)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {args.summary_csv}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
