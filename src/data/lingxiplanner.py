"""Timestamped LingxiPlanner recordings."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

from . import LINGXI_CAMERAS
from .base import BaseDatasetAdapter, image_ref, milliseconds
from .fields import read_boxes
from .schema import Diagnostic, Frame


def _collections(parent: Path) -> Iterator[Path]:
    # Filter by name before stat: a session can contain thousands of recordings.
    with os.scandir(parent) as entries:
        for child in entries:
            if ".record." in child.name or child.name.endswith((".record", ".clip")):
                continue
            if child.is_dir(follow_symlinks=False):
                yield Path(child.path)


class LingxiPlannerAdapter(BaseDatasetAdapter):
    cameras = (
        *LINGXI_CAMERAS,
        {"source": "LeftFront", "name": "camera_front_left", "width": 960, "height": 768},
        {"source": "RightFront", "name": "camera_front_right", "width": 960, "height": 768},
    )
    frame_dir = "data"
    calibration_path = "calib.json"
    pose_path = "map/pose.json"
    od_time_basis = "frame_directory_timestamp"

    def _scene_names(self, name: str) -> set[str]:
        # The exporter appends _clip00 to a whole recording. Never silently
        # substitute the entire recording for some other requested clip.
        if re.search(r"_clip[0-9]+$", name) and not name.endswith("_clip00"):
            raise ValueError(f"Unsupported clip for {name!r}. Only _clip00 is defined.")
        exported = re.fullmatch(r"lingxi_([0-9]{14})_([0-9]+)_clip00", name)
        if exported:
            return {f"{exported[1]}.record.{exported[2]}"}
        if re.fullmatch(r"[0-9]{14}\.record\.[0-9]+_clip00", name):
            return {name.removesuffix("_clip00")}
        return {name}

    def _scene_parents(self, root: Path) -> Iterator[Path]:
        # Accept a recording parent, a platform, or the root above all platforms.
        # The dated session directory is the last level above real recordings.
        session = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}_")
        yield root
        if session.match(root.name):
            return
        for child in _collections(root):
            yield child
            if not session.match(child.name) and not self._is_recording(child):
                yield from _collections(child)

    def read_frame(self, root: Path, folder: Path, index: int, issues: list[Diagnostic]) -> Frame:
        key = folder.name
        boxes = read_boxes(root / "gt_info/od/auto_label/latest" / f"{key}.json", index, issues)
        try:
            frame_time = milliseconds(key)
        except ValueError as error:
            issues.append(Diagnostic("error", "invalid_frame_time", str(error), index, path=key))
            frame_time = None

        # The final underscore separates the sensor timestamp. Raw names can
        # contain other underscores, and each camera has its own capture time.
        candidates: dict[str, list[Path]] = {}
        for path in folder.iterdir():
            if path.suffix.lower() in {".jpg", ".jpeg"}:
                source, sep, _ = path.stem.rpartition("_")
                if sep:
                    candidates.setdefault(source, []).append(path)
        images = {}
        for camera in self.config.cameras:
            paths = candidates.get(camera.source, [])
            if len(paths) != 1:
                code = "duplicate_image" if paths else "missing_image"
                issues.append(
                    Diagnostic(
                        "error",
                        code,
                        f"Expected one {camera.source} JPEG, found {len(paths)}",
                        index,
                        camera.name,
                        folder.relative_to(root).as_posix(),
                    )
                )
                continue
            path = paths[0]
            ref = image_ref(
                root, folder, path.name, path.stem.rsplit("_", 1)[1], index, camera.name, issues
            )
            if ref is not None:
                images[camera.name] = ref
        return Frame(
            index, key, frame_time, images, frame_time if boxes is not None else None, boxes
        )
