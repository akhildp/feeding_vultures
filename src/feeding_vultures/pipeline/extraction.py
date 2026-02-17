from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import cv2

from feeding_vultures.utils.io import ensure_dir, write_json


def _normalize_image_format(value: str) -> str:
    image_format = value.lower().strip()
    if image_format not in {"jpg", "jpeg", "png"}:
        raise ValueError("image_format must be one of: jpg, jpeg, png")
    return "jpg" if image_format == "jpeg" else image_format


def run_frame_extraction(config: dict) -> dict:
    input_video = Path(config["paths"]["input_video"])
    images_dir = ensure_dir(config["paths"]["images_dir"])
    labels_dir = ensure_dir(config["paths"]["labels_dir"])
    manifest_path = Path(config["paths"]["manifest_path"])
    ensure_dir(manifest_path.parent)

    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    frame_stride = int(config["run"].get("frame_stride", 1))
    start_frame = int(config["run"].get("start_frame", 0))
    max_frames = int(config["run"].get("max_frames", 0))
    overwrite = bool(config["run"].get("overwrite", False))
    image_format = _normalize_image_format(str(config["run"].get("image_format", "jpg")))
    jpeg_quality = int(config["run"].get("jpeg_quality", 95))

    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")
    if start_frame < 0:
        raise ValueError("start_frame must be >= 0")
    if max_frames < 0:
        raise ValueError("max_frames must be >= 0")

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_video}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    write_params = []
    if image_format == "jpg":
        write_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]

    rows: list[dict[str, object]] = []
    frames_seen = 0
    frames_extracted = 0

    start = perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        current_frame_index = start_frame + frames_seen
        frames_seen += 1

        if frames_seen == 1:
            should_sample = True
        else:
            should_sample = (frames_seen - 1) % frame_stride == 0

        if not should_sample:
            continue

        frame_stem = f"frame_{current_frame_index:07d}"
        image_path = images_dir / f"{frame_stem}.{image_format}"
        label_path = labels_dir / f"{frame_stem}.txt"

        if image_path.exists() and not overwrite:
            continue

        ok_write = cv2.imwrite(str(image_path), frame, write_params)
        if not ok_write:
            raise RuntimeError(f"Failed to write image: {image_path}")

        label_path.touch(exist_ok=True)

        rows.append(
            {
                "frame_index": current_frame_index,
                "image_path": str(image_path),
                "label_path": str(label_path),
                "split": "train",
                "is_annotated": 0,
            }
        )

        frames_extracted += 1
        if max_frames > 0 and frames_extracted >= max_frames:
            break

    elapsed_sec = perf_counter() - start
    cap.release()

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame_index", "image_path", "label_path", "split", "is_annotated"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "input_video": str(input_video),
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "manifest_path": str(manifest_path),
        "frame_stride": frame_stride,
        "start_frame": start_frame,
        "max_frames": max_frames,
        "frames_seen": frames_seen,
        "frames_extracted": frames_extracted,
        "elapsed_sec": elapsed_sec,
        "extract_fps": (frames_extracted / elapsed_sec) if elapsed_sec > 0 else 0.0,
        "image_format": image_format,
    }

    report_path = manifest_path.with_suffix(".summary.json")
    write_json(summary, report_path)
    return summary
