# Modeling Strategy for Time Spent per Bird

## Short Answer
For accurate **time spent by each bird**, use a **tracking-first pipeline on continuous video**.

## Why Not Only 6–10s Clip Models
- Clip models are useful for temporal behavior classification.
- They are not sufficient by themselves for long-term identity continuity.
- Time spent requires maintaining a stable ID over time, including across occlusions.

## Recommended Stack
1. Frame-level detector (YOLO fine-tuned on vulture data).
2. Multi-object tracker (ByteTrack/BoT-SORT).
3. Per-track dwell-time aggregation (`frames_present / fps`).
4. Optional track stitching across gaps and re-identification for longer continuity.

## Where 6–10s Clips Help
- Efficient annotation review and dataset curation.
- Temporal behavior labels (feeding, perching, aggression).
- Hard-negative mining and condition balancing.

## Current Implementation
- Tracking + dwell pipeline: `scripts/run_tracking_dwell.py`.
- Clip generation pipeline: `scripts/run_extract_clips.py`.

This hybrid gives both robust time accounting and a path to richer temporal modeling.
