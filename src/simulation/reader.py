"""Read the artifact and its runtime provider with the configured AlpaSim installation."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

from ..environment.runtime import launch
from ..pipeline.artifacts import read, sha256, write


def validate_artifact(usdz, output, *, expected=None):
    """Allow a standalone CPU check without data, or compare against NCore verification."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    path = Path(usdz).resolve(strict=True)
    if path.suffix.lower() != ".usdz" or path.stat().st_size == 0:
        raise ValueError("Expected a nonempty USDZ")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("USDZ integrity check failed")
        entries = archive.namelist()
    from alpasim_runtime.data_source_loader import ArtifactDataSourceProvider
    from alpasim_utils.artifact import Artifact

    scene = Artifact(str(path))
    rig = scene.rig
    bounds = rig.trajectory.time_range_us
    provider = ArtifactDataSourceProvider.from_path(str(path), smooth_trajectories=False)
    registered = provider.get_data_source(scene.scene_id)
    poses = len(registered.rig.trajectory.timestamps_us)
    cameras = {}
    first_frame_end_us = {}
    errors = []
    for camera in rig.camera_ids:
        name = camera.logical_name
        ranges = rig.camera_frame_ranges_us[camera.unique_id]
        if name in cameras or not len(ranges):
            errors.append(f"Duplicate or empty camera: {name}")
        cameras[name] = len(ranges)
        first_frame_end_us[name] = int(ranges[0].stop)
        previous = None
        for interval in ranges:
            if not bounds.start <= interval.start < interval.stop <= bounds.stop:
                errors.append(f"{name} has an invalid or out-of-range exposure")
                break
            if previous is not None and interval.start <= previous:
                errors.append(f"{name} has non-increasing exposures")
                break
            previous = interval.start
    if not cameras or set(cameras) != set(scene.metadata.sensors.camera_ids):
        errors.append("Inconsistent sensor metadata")
    if (
        poses < 1
        or sorted(provider.source_ids) != [scene.scene_id]
        or rig.sequence_id != scene.scene_id
    ):
        errors.append("Inconsistent trajectory or scene identity")
    if expected is not None:
        if not expected.get("verified") or scene.scene_id != expected["sequence_id"]:
            errors.append("Unverified NCore input or wrong scene")
        if poses != expected["rig_pose_samples"]:
            errors.append("Rig pose count differs from NCore")
        if cameras != {
            name: cam["decoded_and_matched_jpegs"] for name, cam in expected["cameras"].items()
        }:
            errors.append("Per-camera frame counts differ from NCore")
    report = {
        "reader_passed": not errors,
        "errors": errors,
        "source": str(path),
        "sha256": sha256(path),
        "scene_id": scene.scene_id,
        "uuid": str(scene.metadata.uuid),
        "entries": entries,
        "trajectory_us": [int(bounds.start), int(bounds.stop)],
        "frame_counts": cameras,
        "first_frame_end_us": first_frame_end_us,
        "provider_poses": poses,
        "traffic_objects": len(scene.traffic_objects),
        "input_od_tracks": expected.get("od_tracks") if expected else None,
    }
    write(Path(output) / "reader.json", report)
    if errors:
        raise ValueError(", ".join(errors))
    return report


def verify(usdz, output, environment, expected=None):
    output = Path(output).absolute()
    artifact = Path(usdz).resolve(strict=True)
    if artifact.suffix.lower() != ".usdz" or artifact.stat().st_size == 0:
        raise ValueError("Expected a nonempty USDZ file")
    launch(
        "reader",
        {"usdz": str(artifact), "output": str(output), "expected": expected},
        environment,
        output / "runtime",
    )
    report = read(output / "reader.json")
    if not report["reader_passed"]:
        raise ValueError("AlpaSim reader rejected the scene")
    return report
