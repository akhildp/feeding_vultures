from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import pandas as pd
from ultralytics import YOLO

from feeding_vultures.utils.io import ensure_dir, write_json


def _parse_exclusion_zones(raw_zones: Iterable[Iterable[float]] | None) -> list[tuple[float, float, float, float]]:
    zones: list[tuple[float, float, float, float]] = []
    if raw_zones is None:
        return zones
    for zone in raw_zones:
        values = list(zone)
        if len(values) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in values]
        zones.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    return zones


def _point_in_zone(px: float, py: float, zone: tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = zone
    return x1 <= px <= x2 and y1 <= py <= y2


def _color_for_track(track_id: int) -> tuple[int, int, int]:
    if track_id < 0:
        return 255, 255, 0
    return ((track_id * 37) % 255, (track_id * 67) % 255, (track_id * 97) % 255)


def _load_track_name_map(path_value: str | None) -> dict[int, str]:
    if not path_value:
        return {}
    path = Path(path_value)
    if not path.exists():
        return {}
    tags_df = pd.read_csv(path)
    required = {"track_id", "bird_name"}
    if not required.issubset(set(tags_df.columns)):
        return {}
    mapping: dict[int, str] = {}
    for row in tags_df.itertuples(index=False):
        try:
            track_id = int(getattr(row, "track_id"))
            bird_name = str(getattr(row, "bird_name")).strip()
            if bird_name:
                mapping[track_id] = bird_name
        except (TypeError, ValueError):
            continue
    return mapping


def run_tracking_and_dwell(config: dict) -> dict:
    input_video = Path(config["paths"]["input_video"])
    output_csv = Path(config["paths"]["output_csv"])
    dwell_csv = Path(config["paths"]["dwell_csv"])
    summary_json = Path(config["paths"]["summary_json"])
    preview_video = Path(config["paths"]["preview_video"])
    bird_tags_csv = config["paths"].get("bird_tags_csv", "")

    ensure_dir(output_csv.parent)
    ensure_dir(dwell_csv.parent)
    ensure_dir(summary_json.parent)
    ensure_dir(preview_video.parent)

    if not input_video.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    model_cfg = config.get("model", {})
    run_cfg = config.get("run", {})
    filter_cfg = config.get("filters", {})

    model = YOLO(model_cfg.get("weights", "yolov8n.pt"))
    classes = model_cfg.get("classes", [14])
    conf = float(model_cfg.get("conf", 0.15))
    iou = float(model_cfg.get("iou", 0.50))
    imgsz = int(model_cfg.get("imgsz", 1280))
    tracker = str(model_cfg.get("tracker", "bytetrack.yaml"))
    device = model_cfg.get("device", "cpu")

    persist_tracks = bool(run_cfg.get("persist_tracks", True))
    max_frames = int(run_cfg.get("max_frames", 0))
    min_track_frames = int(run_cfg.get("min_track_frames", 3))
    save_preview = bool(run_cfg.get("save_preview", True))
    show_timers = bool(run_cfg.get("show_timers", True))
    show_live_count = bool(run_cfg.get("show_live_count", True))

    min_box_area = float(filter_cfg.get("min_box_area_px", 0.0))
    max_box_area = float(filter_cfg.get("max_box_area_px", 1e12))
    min_aspect_ratio = float(filter_cfg.get("min_aspect_ratio", 0.0))
    max_aspect_ratio = float(filter_cfg.get("max_aspect_ratio", 1e12))
    exclusion_zones = _parse_exclusion_zones(filter_cfg.get("exclusion_zones"))

    static_filter_cfg = filter_cfg.get("track_static_filter", {})
    static_filter_enabled = bool(static_filter_cfg.get("enabled", False))
    static_min_frames = int(static_filter_cfg.get("min_frames", 20))
    static_max_center_std_px = float(static_filter_cfg.get("max_center_std_px", 2.5))
    static_max_area_cv = float(static_filter_cfg.get("max_area_cv", 0.08))
    static_max_mean_conf = float(static_filter_cfg.get("max_mean_conf", 0.40))

    track_name_map = _load_track_name_map(bird_tags_csv)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0:
        fps = 25.0

    writer = None
    if save_preview:
        writer = cv2.VideoWriter(
            str(preview_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    frame_index = -1
    per_detection_rows: list[dict] = []
    raw_detections = 0
    dropped_detection_filters = 0
    track_frame_counts: dict[int, int] = {}
    max_live_birds_in_frame = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_index += 1
        if max_frames > 0 and frame_index >= max_frames:
            break

        result = model.track(
            source=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            classes=classes,
            tracker=tracker,
            persist=persist_tracks,
            device=device,
            verbose=False,
        )[0]

        boxes = result.boxes
        kept_for_preview: list[tuple[float, float, float, float, int, float]] = []
        if boxes is not None and boxes.xyxy is not None:
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
            confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
            clss = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else boxes.cls

            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().numpy() if hasattr(boxes.id, "cpu") else boxes.id
            else:
                track_ids = [-1] * len(xyxy)

            for det_idx, box in enumerate(xyxy):
                raw_detections += 1
                x1, y1, x2, y2 = [float(v) for v in box]
                width_box = max(0.0, x2 - x1)
                height_box = max(0.0, y2 - y1)
                area = width_box * height_box
                aspect_ratio = width_box / max(height_box, 1e-6)
                center_x = x1 + width_box / 2.0
                center_y = y1 + height_box / 2.0

                center_in_exclusion = any(_point_in_zone(center_x, center_y, zone) for zone in exclusion_zones)
                is_valid = (
                    area >= min_box_area
                    and area <= max_box_area
                    and aspect_ratio >= min_aspect_ratio
                    and aspect_ratio <= max_aspect_ratio
                    and not center_in_exclusion
                )
                if not is_valid:
                    dropped_detection_filters += 1
                    continue

                track_id = int(track_ids[det_idx]) if det_idx < len(track_ids) else -1
                conf_score = float(confs[det_idx])
                per_detection_rows.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_sec": frame_index / fps,
                        "track_id": track_id,
                        "class_id": int(clss[det_idx]),
                        "conf": conf_score,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "width": width_box,
                        "height": height_box,
                        "area": area,
                        "aspect_ratio": aspect_ratio,
                        "center_x": center_x,
                        "center_y": center_y,
                    }
                )
                kept_for_preview.append((x1, y1, x2, y2, track_id, conf_score))

        active_track_ids = sorted({track_id for _, _, _, _, track_id, _ in kept_for_preview if track_id >= 0})
        for track_id in active_track_ids:
            track_frame_counts[track_id] = track_frame_counts.get(track_id, 0) + 1
        max_live_birds_in_frame = max(max_live_birds_in_frame, len(active_track_ids))

        if writer is not None:
            frame_out = frame.copy()
            for x1, y1, x2, y2, track_id, conf_score in kept_for_preview:
                color = _color_for_track(track_id)
                cv2.rectangle(frame_out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                display_name = track_name_map.get(track_id, f"id={track_id}")
                timer_text = ""
                if show_timers and track_id >= 0:
                    elapsed_sec = track_frame_counts.get(track_id, 0) / fps
                    timer_text = f" t={elapsed_sec:.1f}s"
                label = f"{display_name} conf={conf_score:.2f}{timer_text}"
                cv2.putText(
                    frame_out,
                    label,
                    (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            if show_live_count:
                live_count_text = f"Live birds: {len(active_track_ids)}"
                frame_time_text = f"t={frame_index / fps:.1f}s frame={frame_index}"
                cv2.putText(
                    frame_out,
                    live_count_text,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame_out,
                    frame_time_text,
                    (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(frame_out)

    cap.release()
    if writer is not None:
        writer.release()

    tracks_df = pd.DataFrame(per_detection_rows)
    if tracks_df.empty:
        tracks_df.to_csv(output_csv, index=False)
        pd.DataFrame(columns=["track_id", "start_frame", "end_frame", "frames_present", "dwell_seconds"]).to_csv(
            dwell_csv, index=False
        )
        summary = {
            "input_video": str(input_video),
            "fps": fps,
            "frames_processed": frame_index + 1,
            "detections": 0,
            "unique_track_ids": 0,
            "note": "No detections found with current threshold/model.",
            "tracks_csv": str(output_csv),
            "dwell_csv": str(dwell_csv),
            "preview_video": str(preview_video) if save_preview else None,
            "max_live_birds_in_frame": 0,
        }
        write_json(summary, summary_json)
        return summary

    tracks_df = tracks_df[tracks_df["track_id"] >= 0].copy()

    dropped_static_tracks = 0
    if static_filter_enabled and not tracks_df.empty:
        stats = (
            tracks_df.groupby("track_id", as_index=False)
            .agg(
                frames_present=("frame_index", "count"),
                center_x_std=("center_x", "std"),
                center_y_std=("center_y", "std"),
                area_mean=("area", "mean"),
                area_std=("area", "std"),
                conf_mean=("conf", "mean"),
            )
            .fillna(0.0)
        )
        stats["center_std"] = (stats["center_x_std"] ** 2 + stats["center_y_std"] ** 2) ** 0.5
        stats["area_cv"] = stats["area_std"] / (stats["area_mean"] + 1e-6)

        static_ids = stats.loc[
            (stats["frames_present"] >= static_min_frames)
            & (stats["center_std"] <= static_max_center_std_px)
            & (stats["area_cv"] <= static_max_area_cv)
            & (stats["conf_mean"] <= static_max_mean_conf),
            "track_id",
        ].astype(int)

        dropped_static_tracks = int(static_ids.nunique())
        if dropped_static_tracks > 0:
            tracks_df = tracks_df[~tracks_df["track_id"].isin(static_ids)].copy()

    tracks_df.to_csv(output_csv, index=False)

    dwell = (
        tracks_df.groupby("track_id", as_index=False)
        .agg(start_frame=("frame_index", "min"), end_frame=("frame_index", "max"), frames_present=("frame_index", "count"))
        .sort_values(by="frames_present", ascending=False)
    )
    dwell = dwell[dwell["frames_present"] >= min_track_frames].copy()
    dwell["dwell_seconds"] = dwell["frames_present"] / fps
    dwell.to_csv(dwell_csv, index=False)

    summary = {
        "input_video": str(input_video),
        "fps": fps,
        "frames_processed": frame_index + 1,
        "raw_detections": int(raw_detections),
        "dropped_by_detection_filters": int(dropped_detection_filters),
        "detections": int(len(tracks_df)),
        "unique_track_ids": int(tracks_df["track_id"].nunique()),
        "dropped_static_tracks": int(dropped_static_tracks),
        "tracks_after_filter": int(len(dwell)),
        "max_live_birds_in_frame": int(max_live_birds_in_frame),
        "min_track_frames": min_track_frames,
        "tag_map_size": int(len(track_name_map)),
        "filters": {
            "min_box_area_px": min_box_area,
            "max_box_area_px": max_box_area,
            "min_aspect_ratio": min_aspect_ratio,
            "max_aspect_ratio": max_aspect_ratio,
            "exclusion_zones": exclusion_zones,
            "track_static_filter_enabled": static_filter_enabled,
        },
        "tracks_csv": str(output_csv),
        "dwell_csv": str(dwell_csv),
        "preview_video": str(preview_video) if save_preview else None,
    }
    write_json(summary, summary_json)
    return summary
