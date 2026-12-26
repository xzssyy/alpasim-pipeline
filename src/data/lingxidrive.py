"""Indexed LingxiDrive .clip recordings."""

from __future__ import annotations

import json
from pathlib import Path

from . import LINGXI_CAMERAS
from .base import BaseDatasetAdapter, image_ref, milliseconds
from .fields import diagnostic_message, read_boxes
from .schema import Diagnostic, Frame


class LingxiDriveAdapter(BaseDatasetAdapter):
    cameras = LINGXI_CAMERAS
    frame_dir = "Data"
    indexed_frames = True
    calibration_path = "Map/calib.json"
    pose_path = "Map/pose.json"
    od_time_basis = "indexed_frame_aligned_to_TrafficlightSlave4K"

    def _scene_names(self, name: str) -> set[str]:
        number = name.removeprefix("lingxi_").removesuffix(".clip")
        if number.isascii() and number.isdigit():
            return {name, f"{number}.clip", f"{number.zfill(7)}.clip"}
        return {name}

    def read_frame(self, root: Path, folder: Path, index: int, issues: list[Diagnostic]) -> Frame:
        key = folder.name
        meta = folder / "frame_meta.json"
        boxes = read_boxes(root / "gt_info/Od" / f"{key}.json", index, issues)
        try:
            data = json.loads(meta.read_bytes())
            frame_time = milliseconds(data["timestamp"])
            available = data["available_sensors"]
            stamps = data["sensor_timestamps"]
            if not isinstance(available, dict) or not isinstance(stamps, dict):
                raise TypeError("Expected available_sensors and sensor_timestamps mappings")
        except (OSError, KeyError, ValueError, TypeError) as error:
            issues.append(
                Diagnostic(
                    "error",
                    "invalid_frame_metadata",
                    diagnostic_message(error),
                    index,
                    path=meta.relative_to(root).as_posix(),
                )
            )
            return Frame(index, key, None, {}, None, boxes)

        images = {}
        owners = {}
        for camera in self.config.cameras:
            filename = available.get(camera.source)
            if not isinstance(filename, str):
                issues.append(
                    Diagnostic(
                        "error",
                        "missing_sensor",
                        f"No mapping for {camera.source}",
                        index,
                        camera.name,
                        meta.relative_to(root).as_posix(),
                    )
                )
                continue
            if filename in owners:
                issues.append(
                    Diagnostic(
                        "error",
                        "duplicate_image",
                        f"Image is already assigned to {owners[filename]}",
                        index,
                        camera.name,
                        meta.relative_to(root).as_posix(),
                    )
                )
                continue
            owners[filename] = camera.name
            ref = image_ref(
                root, folder, filename, stamps.get(filename), index, camera.name, issues
            )
            if ref is not None:
                images[camera.name] = ref

        # Drive OD is frame-indexed. The legacy export associates boxes with the
        # front camera exposure, even when a user selects only side images.
        od_time = None
        if boxes is not None:
            try:
                od_time = milliseconds(stamps[available["TrafficlightSlave4K"]])
            except (ValueError, KeyError, TypeError):
                issues.append(
                    Diagnostic(
                        "warning",
                        "od_time_unavailable",
                        "No TrafficlightSlave4K timestamp for indexed OD alignment",
                        index,
                    )
                )
        return Frame(index, key, frame_time, images, od_time, boxes)
