"""Read scene lists and select source adapters without importing any vendor runtimes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config.data import DatasetConfig
    from .base import BaseDatasetAdapter


LINGXI_CAMERAS = (
    {"source": "TrafficlightSlave4K", "name": "camera_front", "width": 960, "height": 540},
    {"source": "LeftMiddle", "name": "camera_left", "width": 960, "height": 768},
    {"source": "RightMiddle", "name": "camera_right", "width": 960, "height": 768},
    {"source": "MiddleRear", "name": "camera_rear", "width": 960, "height": 768},
)


def _adapters():
    # Keep the vendor workers independent of the host profile loader.
    from .lingxidrive import LingxiDriveAdapter
    from .lingxiplanner import LingxiPlannerAdapter

    return {"lingxidrive": LingxiDriveAdapter, "lingxiplanner": LingxiPlannerAdapter}


def create_adapter(config: DatasetConfig) -> BaseDatasetAdapter:
    """Select a reader by its profile key without loading any vendor libraries."""
    adapters = _adapters()
    if config.adapter not in adapters:
        raise ValueError(f"Unknown adapter {config.adapter!r}. Choose from {', '.join(adapters)}")
    return adapters[config.adapter](config)


def _unique_fields(pairs):
    # json.loads otherwise silently keeps only the last path or dataset.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_metadata(path: str | Path) -> list[dict]:
    """Validate the portable JSON list without accessing any recording."""
    from ..config import _check_fields, _integer, _name

    path = Path(path).expanduser()
    try:
        entries = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
        if not isinstance(entries, list) or not entries:
            raise ValueError("Expected a non-empty list of scene entries")
        adapters = _adapters()
        seen = set()
        for index, entry in enumerate(entries):
            field = f"scenes[{index}]"
            _check_fields(entry, {"dataset", "path", "scene", "start", "stop"}, field)
            dataset = _name(entry.get("dataset"), f"{field}.dataset")
            if dataset not in adapters:
                raise ValueError(f"{field}.dataset: choose from {', '.join(adapters)}")
            root = entry.get("path")
            if not isinstance(root, str) or not root.strip() or "\x00" in root:
                raise ValueError(f"{field}.path: expected a non-empty directory path")
            if "scene" in entry:
                name = _name(entry["scene"], f"{field}.scene")
                if name != name.strip() or any(c in name for c in "*?[]"):
                    raise ValueError(f"{field}.scene: expected a single exact name")
            start = _integer(entry.get("start", 0), f"{field}.start", 0)
            if "stop" in entry:
                _integer(entry["stop"], f"{field}.stop", start + 1)
            key = (dataset, root, entry.get("scene"))
            if key in seen:
                raise ValueError(f"{field}: duplicate recording {key}")
            seen.add(key)
        return entries
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _entry_config(path, entry, profile, *, start=None, stop=None):
    """Resolve just this recording. Unselected datasets need no mounted storage."""
    from ..config import expand_path
    from ..config.data import load_config

    dataset = entry["dataset"]
    config = load_config(
        profile,
        dataset=dataset,
        root=path.parent / Path(expand_path(entry["path"], "path")).expanduser(),
        start=entry.get("start") if start is None else start,
        stop=entry.get("stop") if stop is None else stop,
    )
    if config.adapter != dataset:
        raise ValueError(f"Profile selects {config.adapter!r}, expected {dataset!r}")
    reader = create_adapter(replace(config, sequence=None))
    folder = reader.resolve_scene(entry["scene"]) if "scene" in entry else reader.sequence_path()
    return replace(reader.config, root=folder)


def select_recording(path, profile, *, dataset=None, sequence=None, start=None, stop=None):
    """A single-output command must select exactly one manifest entry."""
    path = Path(path).expanduser().absolute()
    matches = [
        row
        for row in load_metadata(path)
        if (dataset is None or row["dataset"] == dataset)
        and (sequence is None or row.get("scene", Path(row["path"]).name) == sequence)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Matched {len(matches)} recordings. Select one with --sequence or --dataset"
        )
    return _entry_config(path, matches[0], profile, start=start, stop=stop)


def load_adapters(
    path: str | Path, *, config=None, config_dir: str | Path | None = None
) -> dict[tuple[str, str], BaseDatasetAdapter]:
    """Resolve every scene before reading frames. The returned readers follow JSON order."""
    from ..config import default_profile

    path = Path(path).expanduser().absolute()
    readers = {}
    recordings = {}
    for index, entry in enumerate(load_metadata(path)):
        dataset = entry["dataset"]
        try:
            profile = (
                Path(config_dir) / f"{dataset}.yaml" if config_dir else config or default_profile()
            )
            selected = _entry_config(path, entry, profile)
            folder = selected.root
            name = entry.get("scene", folder.name)
            key = (dataset, name)
            if key in readers:
                raise ValueError(f"Duplicate scene key {key}")
            if folder in recordings:
                raise ValueError(f"Same recording as scenes[{recordings[folder]}]: {folder}")
            recordings[folder] = index
            readers[key] = create_adapter(selected)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: scenes[{index}] ({dataset}): {exc}") from exc
    return readers
