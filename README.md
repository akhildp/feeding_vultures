# Feeding Vultures

This project analyzes a stationary-camera nest video to:
- detect vultures,
- track individuals over time,
- estimate time spent per tracked bird,
- show a live bird count and per-bird timers in an annotated output video.

## How the Model Works

The system is a **tracking-first video pipeline**:

1. **Detection (per frame)**
   - A YOLO model detects birds in each frame.
   - Main configs: model weights, confidence threshold, IoU threshold, image size.

2. **Tracking (across frames)**
   - ByteTrack associates detections into persistent `track_id`s.
   - This turns frame-level boxes into bird trajectories over time.

3. **Filtering**
   - Optional post-filters remove obvious noise:
     - min/max box area,
     - aspect-ratio limits,
     - exclusion zones (e.g., carcass region),
     - static-track suppression.

4. **Timing and Counting**
   - For each active track, the pipeline accumulates frames seen.
   - Timer per bird is computed as:
     - `timer_seconds = track_frames_seen / fps`
   - Live bird count is the number of unique active track IDs in that frame.

5. **Outputs**
   - Annotated video with boxes, IDs/names, timers, and live count.
   - Per-frame track CSV for analysis.
   - Dwell-time CSV summarizing time per track.
   - Run summary JSON with quality and filter stats.

## Why This Design

For your objective (time spent per bird), continuous tracking is more important than clip-only classification.

- Clip models are useful for behavior recognition.
- But dwell-time estimation requires stable IDs across time.
- So the core path is: **detect -> track -> aggregate time**.

## Main Run Commands

### 1) Full tracking run (standard)
```bash
python scripts/run_tracking_dwell.py --config configs/tracking.yaml
```

### 2) Full tracking run (high recall, helps undercounting)
```bash
python scripts/run_tracking_dwell.py --config configs/tracking_high_recall.yaml
```

### 3) Frame extraction for annotation
```bash
python scripts/run_extract_frames.py --config configs/extraction.yaml
```

### 4) Optional clip extraction (temporal dataset)
```bash
python scripts/run_extract_clips.py --config configs/clips.yaml
```

## Core Artifacts

- Tracking preview video (standard): `outputs/visualizations/tracking_preview.mp4`
- Tracking preview video (high recall): `outputs/visualizations/tracking_preview_high_recall.mp4`
- Per-frame detections/tracks: `outputs/reports/tracks_per_frame.csv`
- Per-track dwell-time: `outputs/reports/dwell_time_by_track.csv`
- Run summary stats: `outputs/reports/tracking_summary.json`

High-recall equivalents are written with `_high_recall` suffix.

## Bird Name Tagging During Review

You can map tracker IDs to bird names using:
- `data/labels/identity/track_tags.csv`

Required columns:
- `track_id,bird_name`

If this file is populated, overlay labels display bird names instead of raw IDs.

## Configs That Matter Most

From `configs/tracking.yaml` (and high-recall variant):

- `model.conf`:
  - lower = higher recall (fewer misses, more false positives),
  - higher = higher precision.

- `model.tracker`:
  - points to ByteTrack parameters.

- `filters.exclusion_zones`:
  - block known false-positive regions (e.g., carcass area), format `[x1, y1, x2, y2]`.

- `filters.min_box_area_px` / `max_box_area_px`:
  - remove implausible box sizes.

- `run.min_track_frames`:
  - minimum frames for a track to appear in dwell summary.

## Bucket-Based Evaluation (Manual Labels)

If you have manual frame buckets (`none`, `one`, `few`, `many`):

1. Create stratified splits:
```bash
python scripts/run_make_bucket_splits.py --manifest data/interim/frame_buckets/frame_bucket_manifest.csv
```

2. Score tracking live-counts against bucket labels:
```bash
python scripts/run_bucket_metrics.py \
  --frame-bucket-manifest data/interim/frame_buckets/frame_bucket_manifest.csv \
  --tracks outputs/reports/tracks_per_frame.csv
```

Outputs:
- `data/splits/frame_bucket_split_summary.csv`
- `outputs/reports/bucket_metrics_summary.csv`

## Next Accuracy Steps

1. Fine-tune YOLO on your own boxed frames.
2. Use `none` bucket frames as hard negatives.
3. Tune exclusion zones and conf threshold together.
4. Re-run bucket metrics after each config/model update.
