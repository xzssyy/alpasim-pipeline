"""Render all recorded rig poses with NuRec and preserve the native clock intervals."""

from __future__ import annotations

import sys
from pathlib import Path

from ..environment.runtime import launch
from ..pipeline.artifacts import read, write
from .reader import verify


def render(usdz, output, cameras, frames):
    # The bundled torchmetrics probes the unrelated transformers stack on import.
    sys.path.insert(0, "")
    from lightning_utilities.core.imports import RequirementCache

    original = RequirementCache.__bool__
    try:
        RequirementCache.__bool__ = lambda obj: (
            False if (obj.requirement or "").startswith("transformers") else original(obj)
        )
        import torchmetrics  # noqa: F401
    finally:
        RequirementCache.__bool__ = original
    from nurec.utils.io.export.render import render as nurec_render

    args = [
        "--artifact-path",
        str(usdz),
        "--output-dir",
        str(output),
        "--image-format",
        "png",
        "--frame-index",
        f"0-{frames - 1}" if frames > 1 else "0",
        "--no-replicate-training-views",
        "--calib-source",
        "training-rig-poses",
    ]
    for camera in cameras:
        args.extend(["--camera-id", camera])
    nurec_render(args=args, standalone_mode=False)


def collect_frames(folder, cameras=None):
    """Read native NuRec output, including archived render directories."""
    root = Path(folder)
    color = root / "color"
    if not color.is_dir():
        raise ValueError(f"No native color frames under {root}")
    available = {p.name for p in color.iterdir() if p.is_dir()}
    if cameras is not None and available != set(cameras):
        raise ValueError(f"Expected {sorted(cameras)}, got {sorted(available)}")
    frames = []
    for camera in sorted(available):
        for row in read(color / camera / "timestamps.json"):
            name = row["file_name"]
            if Path(name).name != name or not name.lower().endswith(".png"):
                raise ValueError(f"Invalid render filename: {name}")
            frames.append(
                {
                    "camera": camera,
                    "frame": row["source_frame_idx"],
                    "start_us": row["frame_start_timestamp_us"],
                    "end_us": row["frame_end_timestamp_us"],
                    "path": str((color / camera / name).relative_to(root)),
                    "offset_left_m": 0,
                }
            )
    if not frames:
        raise ValueError("No rendered observations")
    return frames


def index_replay(folder, reader):
    if not reader["reader_passed"]:
        raise ValueError("Scene did not pass reader verification")
    frames = collect_frames(folder, reader["frame_counts"])
    for cam, count in reader["frame_counts"].items():
        rows = sorted((row for row in frames if row["camera"] == cam), key=lambda r: r["frame"])
        if [row["frame"] for row in rows] != list(range(count)):
            raise ValueError(f"Incomplete frame indices for {cam}")
        if len({row["path"] for row in rows}) != len(rows):
            raise ValueError(f"Reused render filename for {cam}")
        previous = None
        for row in rows:
            if (
                not (Path(folder) / row["path"]).is_file()
                or not 0 <= row["end_us"] - row["start_us"] <= 1
                or (previous is not None and row["start_us"] <= previous)
            ):
                raise ValueError(f"Missing frame or invalid time: {row}")
            previous = row["start_us"]
    return write(
        Path(folder) / "replay.json",
        {"sequence_id": reader["scene_id"], "artifact_sha256": reader["sha256"], "frames": frames},
    )


def replay(usdz, output, environment, *, expected=None):
    from .video import make_video

    reader = verify(usdz, output / "verification", environment, expected)
    counts = reader["frame_counts"]
    if len(set(counts.values())) != 1:
        raise ValueError("This renderer requires equal camera frame counts")
    folder = output / "render"
    launch(
        "render",
        {
            "usdz": str(Path(usdz).resolve()),
            "output": str(folder),
            "cameras": list(counts),
            "frames": next(iter(counts.values())),
        },
        environment,
        output / "runtime",
    )
    index = index_replay(folder, reader)
    camera = "camera_front" if "camera_front" in counts else next(iter(counts))
    video = make_video(index, folder, output / "front.mp4", camera)
    write(output / "video.json", video)
    return folder / "replay.json"
