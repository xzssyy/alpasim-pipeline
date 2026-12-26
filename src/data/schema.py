"""Framework-independent, JSON-serializable observations before geometry conversion."""

from __future__ import annotations

from dataclasses import dataclass

from ..config.data import CameraConfig


@dataclass(frozen=True)
class Diagnostic:
    level: str
    code: str
    message: str
    frame: int | None = None
    camera: str | None = None
    path: str | None = None


@dataclass(frozen=True)
class CameraCalibration:
    """Raw calibration in sensor coordinates. Matrices are flattened row-major."""

    source: str
    intrinsics: tuple[float, ...]
    rotation: tuple[float, ...]
    translation: tuple[float, ...]
    distortion_mode: int
    distortion: tuple[float, ...]


@dataclass(frozen=True)
class Pose:
    timestamp_us: int
    position: tuple[float, ...]
    quaternion_xyzw: tuple[float, ...]


@dataclass(frozen=True)
class Box3D:
    """Preserve raw category, track identity and [x, y, z, length, width, height, yaw]."""

    track_id: str
    label: str
    region: tuple[float, ...]


@dataclass(frozen=True)
class ImageRef:
    path: str  # POSIX path relative to the sequence, independent of its mount point
    timestamp_us: int


@dataclass(frozen=True)
class Frame:
    """Store frame, sensor and OD alignment times separately, even when equal."""

    index: int  # Zero-based ordinal before slicing
    source_key: str  # Original folder name, including leading zeros
    timestamp_us: int | None
    images: dict[str, ImageRef]
    od_timestamp_us: int | None
    boxes: list[Box3D] | None  # None means unavailable, [] means observed empty


@dataclass(frozen=True)
class SceneRecord:
    adapter: str
    sequence_id: str
    cameras: tuple[CameraConfig, ...]
    calibrations: dict[str, CameraCalibration]  # keyed by logical camera
    poses: list[Pose]  # Full source timeline, including context outside selected frames
    frames: list[Frame]
    od_time_basis: str
    diagnostics: list[Diagnostic]
    schema_version: int = 1
