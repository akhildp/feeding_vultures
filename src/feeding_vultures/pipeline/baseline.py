from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2

from feeding_vultures.utils.io import ensure_dir, write_json


def run_baseline(config: dict) -> dict:
    input_video = Path(config["paths"]["input_video"])
    output_dir = Path(config["paths"]["output_dir"])

    runs_dir = ensure_dir(output_dir / "runs")
    reports_dir = ensure_dir(output_dir / "reports")
    visualizations_dir = ensure_dir(output_dir / "visualizations")

    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_video}")

    frame_stride = int(config["run"].get("frame_stride", 1))
    max_frames = int(config["run"].get("max_frames", 0))
    write_preview_video = bool(config["run"].get("write_preview_video", True))
    preview_max_frames = int(config["run"].get("preview_max_frames", 300))

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps_fallback = float(config["preview"].get("fps_fallback", 20))
    preview_fps = source_fps if source_fps > 0 else fps_fallback

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if write_preview_video:
        preview_path = visualizations_dir / "baseline_preview.mp4"
        writer = cv2.VideoWriter(
            str(preview_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            preview_fps,
            (width, height),
        )

    font_scale = float(config["preview"].get("font_scale", 0.7))
    line_thickness = int(config["preview"].get("line_thickness", 2))

    total_seen = 0
    total_processed = 0
    preview_written = 0

    start = perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        total_seen += 1
        if frame_stride > 1 and (total_seen - 1) % frame_stride != 0:
            continue

        total_processed += 1

        if writer is not None and preview_written < preview_max_frames:
            text = f"frame={total_seen} processed={total_processed}"
            cv2.putText(
                frame,
                text,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 255, 255),
                line_thickness,
                cv2.LINE_AA,
            )
            writer.write(frame)
            preview_written += 1

        if max_frames > 0 and total_processed >= max_frames:
            break

    elapsed_sec = perf_counter() - start

    cap.release()
    if writer is not None:
        writer.release()

    summary = {
        "input_video": str(input_video),
        "resolution": {"width": width, "height": height},
        "source_fps": source_fps,
        "frame_stride": frame_stride,
        "frames_seen": total_seen,
        "frames_processed": total_processed,
        "preview_frames_written": preview_written,
        "elapsed_sec": elapsed_sec,
        "processed_fps": (total_processed / elapsed_sec) if elapsed_sec > 0 else 0.0,
        "artifacts": {
            "runs_dir": str(runs_dir),
            "reports_dir": str(reports_dir),
            "visualizations_dir": str(visualizations_dir),
            "preview_video": str(visualizations_dir / "baseline_preview.mp4") if write_preview_video else None,
        },
    }

    write_json(summary, reports_dir / "baseline_summary.json")
    return summary
