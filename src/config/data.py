"""Load one dataset profile without importing any sensor or GPU runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from . import _check_fields, _integer, _name, expand_path, read_profile


@dataclass(frozen=True)
class CameraConfig:
    """Map one raw sensor to a logical camera and a target size in pixels."""

    source: str
    name: str
    width: int
    height: int


@dataclass(frozen=True)
class DatasetConfig:
    """Select frames by zero-based ordinal in chronological order, stop excluded."""

    adapter: str
    root: Path
    cameras: tuple[CameraConfig, ...]
    start: int = 0
    stop: int | None = None
    sequence: str | None = None


def _cameras(rows: object) -> tuple[CameraConfig, ...]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("cameras: expected a non-empty list")
    cameras = []
    sources, names = set(), set()
    for index, row in enumerate(rows):
        field = f"cameras[{index}]"
        _check_fields(row, {"source", "name", "width", "height"}, field)
        camera = CameraConfig(
            source=_name(row.get("source"), f"{field}.source"),
            name=_name(row.get("name"), f"{field}.name"),
            width=_integer(row.get("width"), f"{field}.width", 1),
            height=_integer(row.get("height"), f"{field}.height", 1),
        )
        if camera.source in sources:
            raise ValueError(f"{field}: duplicate camera source {camera.source!r}")
        if camera.name in names:
            raise ValueError(f"{field}: duplicate camera name {camera.name!r}")
        sources.add(camera.source)
        names.add(camera.name)
        cameras.append(camera)
    return tuple(cameras)


def load_config(
    path: str | Path,
    *,
    dataset: str | None = None,
    root: str | Path | None = None,
    sequence: str | None = None,
    start: int | None = None,
    stop: int | None = None,
) -> DatasetConfig:
    """Apply CLI overrides before validating the final frame selection.

    A relative root in YAML belongs to the profile's directory. A relative
    command-line root belongs to the caller's working directory.
    """
    path = Path(path)
    try:
        path = path.expanduser()
        data = read_profile(path)
        if "environment" in data or "training" in data:
            from ..data import _adapters

            key = data.get("adapter")
            adapters = _adapters()
            if key != "auto" and key not in adapters:
                raise ValueError(f"Unknown adapter {key!r}")
            if key == "auto":
                if not dataset:
                    raise ValueError("adapter: auto requires --dataset or a scene manifest")
                key = dataset
            if key not in adapters or (dataset is not None and key != dataset):
                raise ValueError(f"Dataset {dataset!r} does not match adapter {key!r}")
            data = {"adapter": key, "cameras": list(adapters[key].cameras)}
        _check_fields(data, {"adapter", "root", "sequence", "start", "stop", "cameras"}, "dataset")
        base = path.parent if root is None else Path.cwd()
        if root is None:
            if not data.get("root"):
                raise ValueError("root: supply a directory with --root or set root in YAML")
            root = expand_path(data["root"], "root")
        if not isinstance(root, (str, Path)) or not str(root).strip() or "\x00" in str(root):
            raise ValueError("root: supply a directory with --root or set root in YAML")
        sequence = data.get("sequence") if sequence is None else sequence
        if sequence is not None:
            sequence = _name(sequence, "sequence")
        start = _integer(data.get("start", 0) if start is None else start, "start", 0)
        stop = data.get("stop") if stop is None else stop
        if stop is not None:
            stop = _integer(stop, "stop", start + 1)
        return DatasetConfig(
            adapter=_name(data.get("adapter"), "adapter"),
            root=(base / Path(root).expanduser()).resolve(),
            cameras=_cameras(data.get("cameras")),
            start=start,
            stop=stop,
            sequence=sequence,
        )
    except (TypeError, ValueError, OSError, RuntimeError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error
