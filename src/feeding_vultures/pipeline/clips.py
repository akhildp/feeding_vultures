from __future__ import annotations

import csv
from pathlib import Path

import cv2

from feeding_vultures.utils.io import ensure_dir, write_json


def split_video_into_clips(config: dict) -> dict:
    input_video = Path(config["paths"]["input_video"])
    output_dir = ensure_dir(config["paths"]["output_dir"])
    manifest_csv = Path(config["paths"]["manifest_csv"])
    ensure_dir(manifest_csv.parent)

    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    run = config.get("run", {})
    clip_seconds = int(run.get("clip_seconds", 8))
    overlap_seconds = int(run.get("overlap_seconds", 0))
    max_clips = int(run.get("max_clips", 0))
    start_seconds = int(run.get("start_seconds", 0))
    output_codec = str(run.get("output_codec", "mp4v"))
    output_ext = str(run.get("output_ext", "mp4")).strip(".")

    if clip_seconds <= 0:
        raise ValueError("clip_seconds must be > 0")
    if overlap_seconds < 0 or overlap_seconds >= clip_seconds:
        raise ValueError("overlap_seconds must be >= 0 and < clip_seconds")

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if fps <= 0:
        fps = 25.0

    start_frame = int(start_seconds * fps)
    clip_frames = int(clip_seconds * fps)
    step_frames = int((clip_seconds - overlap_seconds) * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    rows: list[dict] = []
    current_start = start_frame
    clips_written = 0

    while current_start < total_frames:
        if max_clips > 0 and clips_written >= max_clips:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, current_start)
        clip_end = min(current_start + clip_frames, total_frames)
        if clip_end <= current_start:
            break

        clip_name = f"clip_{clips_written:04d}_{current_start:07d}_{clip_end:07d}.{output_ext}"
        clip_path = output_dir / clip_name
        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter_fourcc(*output_codec),
            fps,
            (width, height),
        )

        frame_ptr = current_start
        frames_in_clip = 0
        while frame_ptr < clip_end:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            frames_in_clip += 1
            frame_ptr += 1

        writer.release()

        rows.append(
            {
                "clip_index": clips_written,
                "clip_path": str(clip_path),
                "start_frame": current_start,
                "end_frame": current_start + frames_in_clip,
                "start_sec": current_start / fps,
                "end_sec": (current_start + frames_in_clip) / fps,
                "frames": frames_in_clip,
            }
        )

        clips_written += 1
        current_start += step_frames

    cap.release()

    with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["clip_index", "clip_path", "start_frame", "end_frame", "start_sec", "end_sec", "frames"],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "input_video": str(input_video),
        "output_dir": str(output_dir),
        "manifest_csv": str(manifest_csv),
        "fps": fps,
        "total_frames": total_frames,
        "clip_seconds": clip_seconds,
        "overlap_seconds": overlap_seconds,
        "clips_written": clips_written,
    }
    write_json(summary, manifest_csv.with_suffix(".summary.json"))
    return summary
