"""Write NCore V4 data and verify it with the official reader before publication."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .geometry import cuboid_to_world

# Preserve the class spellings used by the reference Car2Sim recipes.
LABELS = {
    "middletruck": "heavy_truck",
    "smallvehicle": "Car",
    "middlebus": "bus",
    "emotorbicycle": "motorcycle",
    "bicycle": "bicycle",
    "cyclist": "cyclist",
    "emotorbicyclist": "motorcycle_with_rider",
    "pedestrian": "pedestrian",
    "tricyclist": "bicycle",
    "cone": "traffic_cone",
}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.array_equal(pose[3], [0, 0, 0, 1])
    ):
        raise ValueError("Expected a finite homogeneous transform")
    r = pose[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) <= 0:
        raise ValueError("Invalid rotation in prepared manifest")
    return pose


def _record_pose(poses, t, value):
    if type(t) is not int or not 0 < t < 2**63:
        raise ValueError(f"Invalid microsecond timestamp {t}")
    pose = _pose(value)
    if not np.allclose(poses.setdefault(t, pose), pose, atol=1e-9, rtol=0):
        raise ValueError(f"Conflicting poses at {t} us")
    return pose


def load_manifest(manifest):
    payload = Path(manifest).read_bytes()
    data = json.loads(payload)
    if data.get("schema_version") != 1 or not data.get("frames") or not data.get("camera_ids"):
        raise ValueError("Expected a nonempty prepared manifest v1")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", data["sequence_id"]):
        raise ValueError("Invalid sequence identifier")
    return data, hashlib.sha256(payload).hexdigest()


def _prepare(data, root, *, camera_only=False):
    frames = data["frames"]
    cameras = data["camera_ids"]
    groups = {name: [] for name in cameras.values()}
    if len(groups) != len(cameras) or len(data["rows"]) != len(frames) * len(cameras):
        raise ValueError("Camera mapping or image count mismatch")
    poses, extrinsics = {}, {}
    names = list(cameras)
    for i, row in enumerate(data["rows"]):
        index, slot = divmod(i, len(names))
        frame = frames[index]
        raw = names[slot]
        name = cameras[raw]
        if (
            frame["frame"] != index
            or row["frame"] != index
            or row["camera"] != raw
            or row["name"] != name
            or row["source_frame"] != frame["source_frame"]
            or row["source_key"] != frame["source_key"]
        ):
            raise ValueError(f"Unexpected frame/camera order at row {i}")
        path = (root / row["path"]).resolve(strict=True)
        if (
            Path(row["path"]).is_absolute()
            or not path.is_relative_to(root)
            or path.suffix != ".jpg"
        ):
            raise ValueError(f"Expected a relative JPEG path at row {i}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"JPEG checksum mismatch at row {i}")
        group = groups[name]
        t = row["timestamp_us"]
        rig = _record_pose(poses, t, row["rig2world"])
        if group and (
            group[-1]["timestamp_us"] >= t
            or any(row[k] != group[0][k] for k in ("K", "height", "width"))
        ):
            raise ValueError(f"Clock or calibration changed unexpectedly at {name} frame {index}")
        c2r = np.linalg.solve(rig, _pose(row["c2w"]))
        c2r[3] = [0, 0, 0, 1]
        if not np.allclose(extrinsics.setdefault(name, c2r), c2r, atol=1e-8, rtol=0):
            raise ValueError(f"Extrinsics changed at {name} frame {index}")
        group.append({**row, "path": str(path)})
    # Use the union of actual observation times. Adding nominal Drive frame
    # times here would insert unmeasured poses and double the historic count.
    for f in frames:
        if not camera_only and f["od_timestamp_us"] is not None:
            _record_pose(poses, f["od_timestamp_us"], f["od_rig"])
    return groups, poses, extrinsics


def prepare(manifest: Path):
    """Return ordered camera groups, pose samples and camera-to-rig transforms."""
    data, _ = load_manifest(manifest)
    return _prepare(data, Path(manifest).resolve().parent)


def model(row):
    """Only the NCore pinhole uses pixel centers at 0.5 instead of 0.0."""
    from ncore.data import OpenCVPinholeCameraModelParameters, ShutterType

    k = np.asarray(row["K"], dtype=np.float32)
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.array_equal(k[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])
    ):
        raise ValueError("Invalid rectified pinhole matrix")
    return OpenCVPinholeCameraModelParameters(
        resolution=np.array([row["width"], row["height"]], dtype=np.uint64),
        shutter_type=ShutterType.GLOBAL,
        principal_point=k[:2, 2] + np.float32(0.5),
        focal_length=k.diagonal()[:2].copy(),
        external_distortion_parameters=None,
        radial_coeffs=np.zeros(6, np.float32),
        tangential_coeffs=np.zeros(2, np.float32),
        thin_prism_coeffs=np.zeros(4, np.float32),
    )


def annotation_records(frames):
    """Expose unavailable annotations and unmapped classes before vendor loading."""
    records = []
    issues = []
    seen = set()
    unknown = set()
    previous = None
    for frame in frames:
        boxes = frame["boxes"]
        t = frame["od_timestamp_us"]
        if boxes is None or t is None:
            issues.append(f"Frame {frame['source_frame']} has no aligned OD observations")
            continue
        for box in boxes:
            track = "od_" + str(box["track_id"])
            if (track, t) in seen:
                raise ValueError(f"Duplicate track {track} at {t} us")
            seen.add((track, t))
            label = box["label"]
            if label not in LABELS:
                unknown.add(label)
                continue
            records.append(
                (track, LABELS[label], t, cuboid_to_world(box["region"], frame["od_rig"]))
            )
        if previous is not None and t <= previous:
            raise ValueError(f"OD timestamps out of order at frame {frame['source_frame']}")
        previous = t
    if unknown:
        issues.append(f"Unmapped OD labels excluded: {sorted(unknown)}")
    if not records:
        issues.append("No mapped OD observations")
    elif len({r[0] for r in records}) == len(records):
        # NuRec 26.10 compute_cuboid_tracks requires at least two timestamps.
        # The NCore archive still includes every mapped single observation.
        issues.append("No OD track has at least two timestamps for NuRec interpolation")
    return records, issues


def _observations(records):
    from ncore.data import BBox3, CuboidTrackObservation, LabelSource

    # GT_ANNOTATION is the slot consumed by NuRec. The sequence metadata
    # preserves the original provenance and disclaims independent validation.
    return [
        CuboidTrackObservation(
            track_id=track,
            class_id=label,
            timestamp_us=t,
            reference_frame_id="world_global",
            reference_frame_timestamp_us=t,
            bbox3=BBox3.from_array(box),
            source=LabelSource.GT_ANNOTATION,
        )
        for track, label, t, box in records
    ]


def write(out, groups, poses, extrinsics, info, *, sequence_id, observations=None):
    """Write rectified pinhole cameras, poses and tracks to an NCore sequence."""
    from ncore.data.v4 import (
        CameraSensorComponent,
        CuboidsComponent,
        IntrinsicsComponent,
        MasksComponent,
        PosesComponent,
        SequenceComponentGroupsReader,
        SequenceComponentGroupsWriter,
    )
    from ncore.impl.common.transformations import HalfClosedInterval
    from upath import UPath

    ts = sorted(poses)
    writer = SequenceComponentGroupsWriter(
        UPath(out), sequence_id, sequence_id, HalfClosedInterval(ts[0], ts[-1] + 1), info
    )
    register = writer.register_component_writer
    graph = register(PosesComponent.Writer, "default")
    graph.store_dynamic_pose(
        "rig", "world", np.stack([poses[t] for t in ts]), np.array(ts, np.uint64)
    )
    graph.store_static_pose("world", "world_global", np.eye(4))
    intrinsics = register(IntrinsicsComponent.Writer, "default")
    unavailable = {"availability": "not_exported"}
    masks = register(MasksComponent.Writer, "default", generic_meta_data=unavailable)
    kwargs = {} if observations else {"generic_meta_data": unavailable}
    register(CuboidsComponent.Writer, "default", **kwargs).store_observations(observations or [])
    for name, rows in groups.items():
        graph.store_static_pose(name, "rig", extrinsics[name])
        intrinsics.store_camera_intrinsics(name, model(rows[0]))
        masks.store_camera_masks(name, {})
        sensor = register(
            CameraSensorComponent.Writer,
            name,
            generic_meta_data={"source_camera": rows[0]["camera"]},
        )
        for row in rows:
            payload = Path(row["path"]).read_bytes()
            if not payload.startswith(b"\xff\xd8") or not payload.endswith(b"\xff\xd9"):
                raise ValueError(f"Invalid JPEG at {name} frame {row['frame']}")
            sensor.store_frame(
                payload,
                "jpeg",
                np.full(2, row["timestamp_us"], np.uint64),
                {},
                {
                    "source_frame": row.get("source_frame", row["frame"]),
                    "export_frame": row["frame"],
                },
            )
    paths = writer.finalize()
    if len(paths) != 1 or paths[0].name != sequence_id + ".ncore4.zarr.itar":
        raise ValueError("Unexpected NCore output files")
    meta = SequenceComponentGroupsReader(paths).get_sequence_meta()
    (out / (sequence_id + ".ncore4.json")).write_text(
        meta.to_json(indent=2) + "\n", encoding="utf-8"
    )


def _verify_observations(seq, expected):
    def key(x):
        return x.timestamp_us, x.track_id

    observed = sorted(seq.get_cuboid_track_observations(), key=key)
    if len(observed) != len(expected):
        raise ValueError("OD observation count changed")
    for actual, source in zip(observed, sorted(expected, key=key)):
        if (
            key(actual) != key(source)
            or actual.class_id != source.class_id
            or actual.source != source.source
            or actual.reference_frame_id != source.reference_frame_id
            or actual.reference_frame_timestamp_us != source.reference_frame_timestamp_us
        ):
            raise ValueError(f"OD observation changed at {key(source)}")
        np.testing.assert_allclose(actual.bbox3.to_array(), source.bbox3.to_array(), atol=1e-6)


def _verify_camera(seq, name, rows, extrinsic):
    sensor = seq.get_camera_sensor(name)
    if sensor.frames_count != len(rows) or sensor.get_mask_images():
        raise ValueError(f"Unexpected frame count or masks for {name}")
    np.testing.assert_allclose(sensor.T_sensor_rig, extrinsic, atol=1e-8, rtol=0)
    times = np.array([row["timestamp_us"] for row in rows], np.uint64)
    np.testing.assert_array_equal(sensor.frames_timestamps_us, np.stack([times, times], axis=1))
    expected = model(rows[0])
    stored = sensor.model_parameters
    if type(expected) is not type(stored) or expected.shutter_type != stored.shutter_type:
        raise ValueError(f"Camera model or shutter changed for {name}")
    for key in (
        "principal_point",
        "resolution",
        "focal_length",
        "radial_coeffs",
        "tangential_coeffs",
        "thin_prism_coeffs",
    ):
        np.testing.assert_array_equal(getattr(expected, key), getattr(stored, key))
    projected = seq.pose_graph.evaluate_poses(
        source_node=name, target_node="world_global", timestamps_us=times
    )
    error = float(np.max(np.abs(projected - np.asarray([row["c2w"] for row in rows]))))
    if not error < 1e-5:
        raise ValueError(f"Camera pose mismatch for {name}: {error}")
    for i, row in enumerate(rows):
        sample = sensor.get_frame_handle(i).get_data()
        if sample.get_encoded_image_data() != Path(row["path"]).read_bytes():
            raise ValueError(f"JPEG changed for {name} frame {i}")
        image = sample.get_decoded_image()
        image.load()
        if image.size != (row["width"], row["height"]) or image.format != "JPEG":
            raise ValueError(f"Decoded JPEG mismatch for {name} frame {i}")
    return {
        "decoded_and_matched_jpegs": len(rows),
        "resolution": stored.resolution.tolist(),
        "focal_px": stored.focal_length.tolist(),
        "principal_px": stored.principal_point.tolist(),
        "max_abs_c2w_error": error,
        "timestamp_us": [int(times[0]), int(times[-1])],
    }


def _export_data(data, root, camera_only):
    groups, poses, extrinsics = _prepare(data, root, camera_only=camera_only)
    if camera_only:
        return groups, poses, extrinsics, [], ["Static export has no OD tracks"]
    return groups, poses, extrinsics, *annotation_records(data["frames"])


def verify_sequence(manifest: Path, output: Path, *, camera_only=False) -> dict:
    """Recheck every sample and return the report without mutating the source."""
    from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4
    from ncore.impl.common.transformations import HalfClosedInterval

    created = now()
    data, digest = load_manifest(manifest)
    name = data["sequence_id"]
    output = Path(output)
    groups, poses, extrinsics, records, issues = _export_data(
        data, Path(manifest).resolve().parent, camera_only
    )
    seq = SequenceLoaderV4(SequenceComponentGroupsReader([output / (name + ".ncore4.json")]))
    if seq.sequence_id != name or seq.generic_meta_data["manifest_sha256"] != digest:
        raise ValueError("NCore and geometry refer to different inputs")
    if set(seq.camera_ids) != set(groups) or seq.lidar_ids or seq.radar_ids:
        raise ValueError("Unexpected NCore sensors")
    if seq.sequence_timestamp_interval_us != HalfClosedInterval(min(poses), max(poses) + 1):
        raise ValueError("Sequence time range changed")
    rig = seq.pose_graph.get_edge("rig", "world")
    world = seq.pose_graph.get_edge("world", "world_global")
    if rig is None or world is None or world.timestamps_us is not None:
        raise ValueError("Required pose graph edges missing or invalid")
    np.testing.assert_array_equal(rig.timestamps_us, np.array(sorted(poses), np.uint64))
    np.testing.assert_allclose(
        rig.T_source_target, np.stack([poses[t] for t in sorted(poses)]), atol=1e-10
    )
    np.testing.assert_array_equal(world.T_source_target, np.eye(4))
    _verify_observations(seq, _observations(records))
    track_counts = Counter(r[0] for r in records)
    cameras = {cam: _verify_camera(seq, cam, rows, extrinsics[cam]) for cam, rows in groups.items()}
    return {
        "created_at": created,
        "updated_at": now(),
        "recorded_at": created,
        "direct_pose_edges": ["rig->world", "world->world_global"],
        "sequence_id": name,
        "rig_pose_samples": len(poses),
        "timestamp_us": [min(poses), max(poses)],
        "cameras": cameras,
        "metadata": seq.generic_meta_data,
        "manifest_sha256": digest,
        "camera_only": camera_only,
        "od_boxes": len(records),
        "od_tracks": len(track_counts),
        "od_single_observation_tracks": sorted(t for t, n in track_counts.items() if n == 1),
        "dynamic_ready": not issues,
        "dynamic_issues": issues,
        "verified": True,
        "store_bytes": (output / (name + ".ncore4.zarr.itar")).stat().st_size,
    }


def write_sequence(
    manifest: Path, output: Path, *, require_dynamic: bool = False, camera_only: bool = False
) -> dict:
    """Stage one sequence and only publish after a full NCore V4 readback."""

    data, digest = load_manifest(manifest)
    name = data["sequence_id"]
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a fresh NCore directory: {output}")
    groups, poses, extrinsics, records, issues = _export_data(
        data, Path(manifest).resolve().parent, camera_only
    )
    if require_dynamic and issues:
        raise ValueError("Dynamic recipe needs complete OD: " + " | ".join(issues))
    stamp = now()
    info = {
        "created_at": stamp,
        "updated_at": stamp,
        "source": data["source_sequence_id"],
        "camera_ids": data["camera_ids"],
        "manifest_sha256": digest,
        "coordinates": "Rig FLU, cameras RDF, world_global = world = local clip FLU in meters.",
        "timing": "Exposure approximated at each sensor timestamp. True shutter timing unknown.",
        "image_model": "Rectified pinhole. OpenCV principal point +0.5 px in NCore.",
        "od_time_basis": data["od_time_basis"],
        "annotation_status": "Source OD may be automated. GT_ANNOTATION is a storage slot. No independent validation or measured ego masks.",
        "dynamic_issues": issues,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ncore-", dir=output.parent) as tmp:
        stage = Path(tmp)
        write(
            stage,
            groups,
            poses,
            extrinsics,
            info,
            sequence_id=name,
            observations=_observations(records),
        )
        report = verify_sequence(manifest, stage, camera_only=camera_only)
        if camera_only:
            from .inputs import digest as sha256

            report["ncore_sha256"] = sha256(stage / f"{name}.ncore4.json")
            report["store_sha256"] = sha256(stage / f"{name}.ncore4.zarr.itar")
        (stage / "verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        output.mkdir(exist_ok=True)
        for file in (name + ".ncore4.zarr.itar", name + ".ncore4.json", "verification.json"):
            (stage / file).rename(output / file)
    return report
