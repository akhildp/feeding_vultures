from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BUCKET_ORDER = ["none", "one", "few", "many"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create stratified train/val/test splits from frame buckets")
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/interim/frame_buckets/frame_bucket_manifest.csv",
        help="Input manifest with bucket and frame_index columns",
    )
    parser.add_argument("--train", type=float, default=0.7, help="Train ratio")
    parser.add_argument("--val", type=float, default=0.15, help="Validation ratio")
    parser.add_argument("--test", type=float, default=0.15, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/splits",
        help="Output directory for split files",
    )
    return parser.parse_args()


def _split_bucket(bucket_df: pd.DataFrame, train_ratio: float, val_ratio: float, seed: int) -> pd.DataFrame:
    shuffled = bucket_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    total = len(shuffled)

    n_train = int(round(total * train_ratio))
    n_val = int(round(total * val_ratio))

    if n_train > total:
        n_train = total
    if n_train + n_val > total:
        n_val = max(0, total - n_train)

    split_labels = ["train"] * n_train + ["val"] * n_val + ["test"] * (total - n_train - n_val)
    shuffled = shuffled.copy()
    shuffled["split"] = split_labels
    return shuffled


def main() -> None:
    args = parse_args()

    if abs((args.train + args.val + args.test) - 1.0) > 1e-6:
        raise ValueError("train + val + test must sum to 1.0")

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    required = {"bucket", "frame_index", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    splits: list[pd.DataFrame] = []
    for bucket in BUCKET_ORDER:
        bucket_df = df[df["bucket"] == bucket]
        if bucket_df.empty:
            continue
        split_df = _split_bucket(bucket_df, args.train, args.val, args.seed)
        splits.append(split_df)

    extra_buckets = sorted(set(df["bucket"].unique()) - set(BUCKET_ORDER))
    for bucket in extra_buckets:
        bucket_df = df[df["bucket"] == bucket]
        split_df = _split_bucket(bucket_df, args.train, args.val, args.seed)
        splits.append(split_df)

    if not splits:
        raise ValueError("No rows found to split.")

    full = pd.concat(splits, ignore_index=True)
    full = full.sort_values(by=["split", "bucket", "frame_index"], na_position="last")

    split_manifest_path = out_dir / "frame_bucket_splits.csv"
    full.to_csv(split_manifest_path, index=False)

    for split_name in ["train", "val", "test"]:
        subset = full[full["split"] == split_name].copy()
        subset.to_csv(out_dir / f"{split_name}_frames.csv", index=False)

    summary = (
        full.groupby(["split", "bucket"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(by=["split", "bucket"])
    )
    summary.to_csv(out_dir / "frame_bucket_split_summary.csv", index=False)

    print(f"Wrote: {split_manifest_path}")
    print("Split counts by bucket:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
