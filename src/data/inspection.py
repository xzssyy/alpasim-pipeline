"""Summarize independent sensor clocks and annotation availability."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .schema import SceneRecord


def _bounds(values):
    return [min(values), max(values)] if values else None


def summarize(scene: SceneRecord) -> dict:
    cameras = {}
    for camera in scene.cameras:
        observed = [f for f in scene.frames if camera.name in f.images]
        times = [f.images[camera.name].timestamp_us for f in observed]
        offsets = [
            f.images[camera.name].timestamp_us - f.timestamp_us
            for f in observed
            if f.timestamp_us is not None
        ]
        cameras[camera.name] = {
            "source": camera.source,
            "target_size_px": [camera.width, camera.height],
            "calibrated": camera.name in scene.calibrations,
            "images": len(times),
            "missing_or_invalid": len(scene.frames) - len(times),
            "time_range_us": _bounds(times),
            "offset_from_frame_us": _bounds(offsets),
        }

    boxes = [box for frame in scene.frames for box in frame.boxes or ()]
    aligned = [f for f in scene.frames if f.boxes is not None and f.od_timestamp_us is not None]
    od_offsets = [f.od_timestamp_us - f.timestamp_us for f in aligned if f.timestamp_us is not None]
    pose_times = [p.timestamp_us for p in scene.poses]
    errors = [asdict(d) for d in scene.diagnostics if d.level == "error"]
    warnings = [asdict(d) for d in scene.diagnostics if d.level == "warning"]
    return {
        "schema_version": scene.schema_version,
        "adapter": scene.adapter,
        "sequence_id": scene.sequence_id,
        "status": "failed" if errors else "passed",
        "frame_count": len(scene.frames),
        "frame_slice": [scene.frames[0].index, scene.frames[-1].index + 1],
        "frame_time_range_us": _bounds(
            [f.timestamp_us for f in scene.frames if f.timestamp_us is not None]
        ),
        "camera_count": len(cameras),
        "image_count": sum(c["images"] for c in cameras.values()),
        "cameras": cameras,
        "source_pose_count": len(pose_times),
        "pose_time_range_us": _bounds(pose_times),
        "observations_outside_pose_range": sum(d["code"] == "pose_out_of_range" for d in errors)
        if pose_times
        else None,
        "max_pose_gap_us": max((b - a for a, b in zip(pose_times, pose_times[1:])), default=None),
        "od_time_basis": scene.od_time_basis,
        "od_time_range_us": _bounds([f.od_timestamp_us for f in aligned]),
        "od_offset_from_frame_us": _bounds(od_offsets),
        "od_unaligned_frames": sum(
            f.boxes is not None and f.od_timestamp_us is None for f in scene.frames
        ),
        "od_boxes": len(boxes),
        "od_tracks": len({b.track_id for b in boxes}),
        "od_labels": dict(sorted(Counter(b.label for b in boxes).items())),
        "od_unavailable_frames": sum(f.boxes is None for f in scene.frames),
        "od_empty_frames": sum(f.boxes == [] for f in scene.frames),
        "od_observed_frames": sum(f.boxes is not None for f in scene.frames),
        "errors": errors,
        "warnings": warnings,
    }


def save_reports(scene: SceneRecord, report: dict, output: Path) -> None:
    """Create a fresh run. Publish the summary last so a partial write is detectable."""
    time = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    stamps = {"created_at": time, "updated_at": time, "recorded_at": time}
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [("scene.json", asdict(scene)), ("inspection.json", report)]:
        temp = output / (name + ".partial")
        with temp.open("x", encoding="utf-8") as f:
            json.dump({**stamps, **data}, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        temp.rename(output / name)
