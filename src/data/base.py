"""Read-only dataset selection and shared validation of observed frames."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from ..config import _name
from ..config.data import DatasetConfig
from .fields import diagnostic_message, read_calibrations, read_poses
from .schema import Diagnostic, Frame, ImageRef, SceneRecord


def milliseconds(value: object) -> int:
    """Integer conversion avoids losing precision on epoch timestamps."""
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive millisecond timestamp")
    return value * 1000


def image_ref(
    root: Path,
    folder: Path,
    filename: str,
    timestamp: object,
    index: int,
    camera: str,
    issues: list[Diagnostic],
) -> ImageRef | None:
    """Validate the file reference and JPEG envelope, without decoding full frames."""
    if (
        not isinstance(filename, str)
        or not filename
        or Path(filename).name != filename
        or filename in {".", ".."}
        or "\0" in filename
    ):
        issues.append(
            Diagnostic(
                "error", "invalid_filename", "Expected a local image filename", index, camera
            )
        )
        return None
    path = folder / filename
    rel = path.relative_to(root).as_posix()
    try:
        stamp = milliseconds(timestamp)
    except ValueError as error:
        issues.append(Diagnostic("error", "invalid_sensor_time", str(error), index, camera, rel))
        return None
    try:
        if not path.is_file():
            raise FileNotFoundError
        with path.open("rb") as image:
            if image.read(2) != b"\xff\xd8":
                raise ValueError("JPEG start marker missing")
            image.seek(-2, 2)
            if image.read(2) != b"\xff\xd9":
                raise ValueError("JPEG end marker missing")
    except FileNotFoundError:
        issues.append(
            Diagnostic("error", "missing_image", "Image file missing", index, camera, rel)
        )
        return None
    except (ValueError, OSError) as error:
        issues.append(
            Diagnostic("error", "invalid_image", diagnostic_message(error), index, camera, rel)
        )
        return None
    return ImageRef(rel, stamp)


class BaseDatasetAdapter(ABC):
    """Implement one directory convention without leaking it into downstream stages."""

    frame_dir: str
    calibration_path: str
    pose_path: str
    od_time_basis: str
    indexed_frames = False

    def __init__(self, config: DatasetConfig):
        self.config = config

    def _is_recording(self, path: Path) -> bool:
        # Data/ and data/ identify different layouts, even on filesystems
        # where a plain is_dir() lookup ignores case.
        return (path / self.frame_dir).is_dir() and any(
            child.name == self.frame_dir for child in path.iterdir()
        )

    def _scene_names(self, name: str) -> set[str]:
        return {name}

    def _scene_parents(self, root: Path) -> Iterator[Path]:
        yield root

    def resolve_scene(self, name: str) -> Path:
        """Resolve a JSON scene identifier without changing explicit --sequence semantics."""
        _name(name, "scene")
        if any(c in name for c in "*?[]"):
            raise ValueError("scene: wildcards are not supported")
        root = self.config.root.resolve()
        if not root.is_dir():
            raise ValueError(f"Dataset root is not a directory: {root}")
        names = self._scene_names(name)
        # Only check named children. Never pick the first of several plausible recordings.
        if self._is_recording(root):
            candidates = [root] if root.name in names else []
        else:
            candidates = (parent / key for parent in self._scene_parents(root) for key in names)
        matches = set()
        for candidate in candidates:
            if not candidate.is_dir():
                continue
            path = candidate.resolve()
            frames = path / self.frame_dir
            if not path.is_relative_to(root) or not frames.resolve().is_relative_to(root):
                raise ValueError(f"Scene {name!r} escapes the dataset root")
            if self._is_recording(path):
                matches.add(path)
        if not matches:
            raise ValueError(f"Scene {name!r} not found under {root} for {self.config.adapter}")
        if len(matches) != 1:
            paths = ", ".join(str(p.relative_to(root)) for p in sorted(matches))
            raise ValueError(f"Ambiguous scene {name!r}: {paths}. Select a narrower root.")
        return matches.pop()

    def list_sequences(self) -> list[str]:
        """Accept a recording or a directory of immediate recording children."""
        root = self.config.root
        if not root.is_dir():
            raise ValueError(f"Dataset root is not a directory: {root}")
        if self._is_recording(root):
            return [root.name]
        return sorted(
            p.name
            for p in root.iterdir()
            if (not p.is_symlink() or p.resolve().is_relative_to(root)) and self._is_recording(p)
        )

    def sequence_path(self, sequence_id: str | None = None) -> Path:
        root = self.config.root
        name = sequence_id if sequence_id is not None else self.config.sequence
        if name is None:
            if self._is_recording(root):
                return root
            raise ValueError(
                f"Expected {self.frame_dir}/ under {root} or select a child with --sequence"
            )
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError("Sequence must be a single child name")
        if root.name == name and self._is_recording(root):
            return root
        selected = (root / name).resolve()
        if not selected.is_relative_to(root) or not self._is_recording(selected):
            raise ValueError(f"Cannot find {self.frame_dir}/ in selected recording: {name}")
        return selected

    @abstractmethod
    def read_frame(self, root: Path, folder: Path, index: int, issues: list[Diagnostic]) -> Frame:
        """Read one source frame, preserving the original observation timestamps."""

    def read_sequence(self, sequence_id: str | None = None) -> SceneRecord:
        root = self.sequence_path(sequence_id)
        cfg = self.config
        issues: list[Diagnostic] = []
        folders = sorted(
            (
                p
                for p in (root / self.frame_dir).iterdir()
                if p.name.isascii() and p.name.isdigit() and p.is_dir()
            ),
            key=lambda p: (int(p.name), p.name),
        )
        stop = len(folders) if cfg.stop is None else cfg.stop
        if not 0 <= cfg.start < stop <= len(folders):
            raise ValueError(
                f"Invalid frame slice [{cfg.start}:{stop}] for {len(folders)} frames in {root.name}"
            )

        # Check both sides of the slice for colliding keys. Otherwise a slice
        # starting between "1" and "0001" would silently select one of them.
        for i in range(max(1, cfg.start), min(stop + 1, len(folders))):
            before, current = folders[i - 1].name, folders[i].name
            delta = int(current) - int(before)
            if delta == 0:
                issues.append(
                    Diagnostic(
                        "error",
                        "duplicate_frame_key",
                        f"Source keys {before} and {current} are numerically identical",
                        i,
                        path=current,
                    )
                )
            elif self.indexed_frames and cfg.start < i < stop and delta > 1:
                issues.append(
                    Diagnostic(
                        "warning",
                        "frame_index_gap",
                        f"Missing {delta - 1} source indices between {before} and {current}",
                        i,
                        path=current,
                    )
                )

        raw = read_calibrations(
            root / self.calibration_path, [c.source for c in cfg.cameras], issues
        )
        calibrations = {c.name: raw[c.source] for c in cfg.cameras if c.source in raw}
        poses = read_poses(root / self.pose_path, issues)
        frames = [self.read_frame(root, folders[i], i, issues) for i in range(cfg.start, stop)]
        bounds = (poses[0].timestamp_us, poses[-1].timestamp_us) if poses else None
        _check_times(frames, bounds, issues)
        return SceneRecord(
            adapter=cfg.adapter,
            sequence_id=root.name,
            cameras=cfg.cameras,
            calibrations=calibrations,
            poses=poses,
            frames=frames,
            od_time_basis=self.od_time_basis,
            diagnostics=issues,
        )


def _check_times(
    frames: list[Frame], bounds: tuple[int, int] | None, issues: list[Diagnostic]
) -> None:
    # Compare observations within a stream. Cameras can legitimately share a timestamp.
    previous: dict[tuple[str, str | None], int] = {}
    for frame in frames:
        times = [("frame", None, frame.timestamp_us)]
        times.extend(("image", name, ref.timestamp_us) for name, ref in frame.images.items())
        if frame.boxes is not None:
            times.append(("od", None, frame.od_timestamp_us))
        for stream, camera, stamp in times:
            if stamp is None:
                continue
            key = (stream, camera)
            if key in previous and stamp <= previous[key]:
                issues.append(
                    Diagnostic(
                        "error",
                        "nonmonotonic_time",
                        f"{stream} time {stamp} us must follow {previous[key]} us",
                        frame.index,
                        camera,
                    )
                )
            previous[key] = stamp
            if bounds and not bounds[0] <= stamp <= bounds[1]:
                issues.append(
                    Diagnostic(
                        "error",
                        "pose_out_of_range",
                        f"{stream} time {stamp} us outside pose coverage {bounds} us",
                        frame.index,
                        camera,
                    )
                )
