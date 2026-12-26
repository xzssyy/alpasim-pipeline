"""Read the field formats shared by LingxiDrive and LingxiPlanner."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from .schema import Box3D, CameraCalibration, Diagnostic, Pose


def diagnostic_message(exc: Exception) -> str:
    # OSError normally includes the full raw-data path. The report names the file separately.
    if isinstance(exc, OSError):
        return exc.strerror or "Cannot read file"
    return str(exc)


def _number(value: object, field: str) -> float:
    # JSON booleans are int subclasses. They are not valid sensor measurements.
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{field} must be a finite number")


def _vector(row: dict, field: str, *sizes: int) -> tuple[float, ...]:
    values = row.get(field)
    if not isinstance(values, list) or len(values) not in sizes:
        expected = " or ".join(map(str, sizes))
        raise ValueError(f"{field} must contain {expected} numbers")
    return tuple(_number(value, field) for value in values)


def _calibration(row: dict) -> CameraCalibration:
    k = _vector(row, "intrinsics_params", 9)
    if k[0] <= 0 or k[4] <= 0 or k[6:] != (0, 0, 1):
        raise ValueError("Expected positive focal lengths and a final row of [0, 0, 1]")
    r = _vector(row, "rotation_params", 9)
    rows = [r[:3], r[3:6], r[6:]]
    # Check ||R Rᵀ - I|| and handedness without normalizing the supplied matrix.
    gram_errors = [
        sum(a * b for a, b in zip(u, v)) - int(i == j)
        for i, u in enumerate(rows)
        for j, v in enumerate(rows)
    ]
    determinant = (
        r[0] * (r[4] * r[8] - r[5] * r[7])
        - r[1] * (r[3] * r[8] - r[5] * r[6])
        + r[2] * (r[3] * r[7] - r[4] * r[6])
    )
    if not (math.hypot(*gram_errors) < 1e-3 and determinant > 0):
        raise ValueError("rotation_params must be a right-handed orthonormal matrix")
    mode = row.get("distortion_mode")
    if type(mode) is not int:
        raise ValueError("distortion_mode must be an integer")
    return CameraCalibration(
        source=row["pose_name"],
        intrinsics=k,
        rotation=r,
        translation=_vector(row, "translation_params", 3),
        distortion_mode=mode,
        distortion=_vector(row, "distortion_params", 4, 8),
    )


def read_calibrations(
    path: Path, sources: Sequence[str], issues: list[Diagnostic]
) -> dict[str, CameraCalibration]:
    """Check only the selected raw camera names, before any resizing or remapping."""
    try:
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict) or not isinstance(payload.get("camera"), list):
            raise TypeError("Expected a camera array")
    except (OSError, ValueError, TypeError) as exc:
        code = (
            "missing_calibration" if isinstance(exc, FileNotFoundError) else "invalid_calibration"
        )
        issues.append(Diagnostic("error", code, diagnostic_message(exc), path=path.name))
        return {}

    result = {}
    for source in sources:
        matches = [
            row
            for row in payload["camera"]
            if isinstance(row, dict) and row.get("pose_name") == source
        ]
        try:
            if len(matches) != 1:
                raise ValueError(f"Expected one calibration for {source}, found {len(matches)}")
            result[source] = _calibration(matches[0])
        except (ValueError, TypeError) as exc:
            code = "invalid_calibration" if matches else "missing_calibration"
            issues.append(Diagnostic("error", code, str(exc), camera=source, path=path.name))
    return result


def read_poses(path: Path, issues: list[Diagnostic]) -> list[Pose]:
    """Preserve raw poses and sort by acquisition time in integer microseconds."""
    try:
        rows = json.loads(path.read_bytes())
        if not isinstance(rows, list) or not rows:
            raise ValueError("Expected a nonempty pose array")
    except (OSError, ValueError, TypeError) as exc:
        code = "missing_poses" if isinstance(exc, FileNotFoundError) else "invalid_pose"
        issues.append(Diagnostic("error", code, diagnostic_message(exc), path=path.name))
        return []

    poses = {}
    for index, row in enumerate(rows):
        try:
            if not isinstance(row, dict):
                raise TypeError("Expected a pose object")
            seconds = _number(row.get("timestamp"), "timestamp")
            if not 0 <= seconds * 1_000_000 < 2**63:
                raise ValueError("timestamp outside the supported microsecond range")
            timestamp = round(seconds * 1_000_000)
            position = _vector(row, "pos", 3)
            quat = _vector(row, "quaternion", 4)
            if not math.isclose(math.hypot(*quat), 1.0, abs_tol=1e-3):
                raise ValueError("Expected a unit quaternion in XYZW order")
        except (ValueError, TypeError) as exc:
            issues.append(
                Diagnostic("error", "invalid_pose", f"pose[{index}] {exc}", path=path.name)
            )
            continue
        if timestamp in poses:
            issues.append(
                Diagnostic(
                    "error",
                    "duplicate_pose_timestamp",
                    f"pose[{index}] repeats {timestamp} us after rounding",
                    path=path.name,
                )
            )
            continue
        poses[timestamp] = Pose(timestamp, position, quat)
    return [poses[key] for key in sorted(poses)]


def _box(row: object) -> Box3D:
    if not isinstance(row, dict):
        raise TypeError("Expected an object")
    track = row.get("trackId")
    if type(track) not in (int, str) or not str(track).strip():
        raise ValueError("Expected an integer or nonempty string trackId")
    label = row.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Expected a nonempty label")
    # Keep the native RFU center and heading. Mapping classes and axes happens later.
    region = _vector(row, "region", 7)
    if min(region[3:6]) <= 0:
        raise ValueError("Length, width and height must be positive")
    return Box3D(str(track), label, region)


def read_boxes(path: Path, frame: int, issues: list[Diagnostic]) -> list[Box3D] | None:
    """Only an observed empty 4D_Obj array means zero objects in this frame."""
    try:
        payload = json.loads(path.read_bytes())
        annotations = payload.get("annotations") if isinstance(payload, dict) else None
        if (
            not isinstance(annotations, list)
            or not annotations
            or not isinstance(annotations[0], dict)
        ):
            raise ValueError("Expected annotations[0]")
        objects = annotations[0].get("4D_Obj")
        if not isinstance(objects, list):
            raise TypeError("Expected an annotations[0].4D_Obj array")
        boxes = {}
        for index, row in enumerate(objects):
            try:
                box = _box(row)
                if box.track_id in boxes:
                    raise ValueError(f"Duplicate trackId {box.track_id}")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"4D_Obj[{index}] {exc}") from exc
            boxes[box.track_id] = box
        return list(boxes.values())
    except FileNotFoundError:
        issues.append(
            Diagnostic("warning", "missing_od", "Missing OD file", frame=frame, path=path.name)
        )
    except (OSError, ValueError, TypeError) as exc:
        issues.append(
            Diagnostic("error", "invalid_od", diagnostic_message(exc), frame=frame, path=path.name)
        )
    return None
