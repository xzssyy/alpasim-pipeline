"""Prepare calibrated JPEGs, their camera poses and independently aligned OD observations."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2 as cv
import numpy as np
from PIL import Image

from .geometry import PoseTimeline, camera_to_rig

if TYPE_CHECKING:
    from .schema import SceneRecord


def _now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _sequence_id(scene):
    """Retain historic full-recording names while keeping the original ID in metadata."""
    name = scene.sequence_id
    if scene.adapter == "lingxidrive":
        name = name.removesuffix(".clip")
    elif scene.adapter == "lingxiplanner" and ".record." in name:
        name = name.replace(".record.", "_") + "_clip00"
    return "lingxi_" + re.sub("[^A-Za-z0-9_-]", "_", name)


def scale_intrinsics(intrinsics, source_size, target_size):
    """Resize OpenCV intrinsics by pixel centers. Both sizes use (width, height)."""
    if min(*source_size, *target_size) <= 0:
        raise ValueError("Image sizes must be positive")
    k = np.array(intrinsics, dtype=float).reshape(3, 3)
    sx, sy = np.array(target_size, dtype=float) / source_size
    k[:2, :] *= np.array([sx, sy])[:, None]
    k[:2, 2] += (np.array([sx, sy]) - 1.0) * 0.5
    return k


def rectification_maps(k, distortion, size):
    """Find a wide centered square-pixel pinhole with an in-bounds bilinear footprint."""
    width, height = size
    if min(size) < 4:
        raise ValueError("Rectification requires at least four pixels on each axis")
    x, y = np.meshgrid(np.arange(width), [0, height - 1])
    u, v = np.meshgrid([0, width - 1], np.arange(height))
    border = np.vstack([np.c_[x.ravel(), y.ravel()], np.c_[u.ravel(), v.ravel()]])
    center = (np.array(size) - 1) * 0.5

    def fits(focal):
        directions = np.c_[(border - center) / focal, np.ones(len(border))]
        uv = cv.projectPoints(directions, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)
        return (uv >= 0.5).all() and (uv <= np.array(size) - 1.5).all()

    lo, hi = k[0, 0] * 0.42, k[0, 0] * 1.1
    # The recorded profiles fit the original search interval. Wider or nonuniform
    # resizes may need a larger upper bound before the same bisection works.
    for _ in range(8):
        if fits(hi):
            break
        hi *= 2
    else:
        raise ValueError("No valid pinhole projection for these intrinsics")
    for _ in range(18):
        mid = (lo + hi) * 0.5
        if fits(mid):
            hi = mid
        else:
            lo = mid
    f = float(np.ceil(hi * 1.005))
    output = np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1.0]])
    mx, my = cv.initUndistortRectifyMap(k, distortion, np.eye(3), output, size, cv.CV_32FC1)
    if not (0 <= mx.min() and mx.max() < width - 1 and 0 <= my.min() and my.max() < height - 1):
        raise ValueError("Rectification would extrapolate beyond the source image")
    return output, cv.convertMaps(mx, my, cv.CV_16SC2)


def _sampson(a, b, relative, k, lens):
    x, y, z = relative[:3, 3]
    essential = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ relative[:3, :3]

    def rays(points):
        p = cv.undistortPointsIter(
            points.reshape(-1, 1, 2),
            k,
            lens,
            None,
            None,
            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 1e-7),
        )
        return np.c_[p.reshape(-1, 2), np.ones(len(points))]

    u, v = rays(a), rays(b)
    left, right = u @ essential.T, v @ essential
    denominator = np.sqrt((left[:, :2] ** 2 + right[:, :2] ** 2).sum(1))
    errors = np.abs((v * left).sum(1)) / np.maximum(denominator, 1e-12)
    return float(np.median(errors) * np.mean([k[0, 0], k[1, 1]]))


def audit_distortion(rows, k, distortion, load, pool):
    """Compare raw versus already corrected images using temporal feature matches."""
    # Preserve the prior 10 Hz sample schedule without requiring exactly 80 frames.
    pairs = [(i, i + 3) for i in range(0, len(rows) - 3, 5)]
    if np.any(distortion) and len(pairs) >= 8:

        def features(i):
            gray = cv.cvtColor(load(i), cv.COLOR_BGR2GRAY)
            keypoints, desc = cv.SIFT_create(nfeatures=1600).detectAndCompute(gray, None)
            return i, (np.array([point.pt for point in keypoints]), desc)

        data = dict(pool.map(features, sorted({i for pair in pairs for i in pair})))

        def measure(pair):
            i, j = pair
            a, da = data[i]
            b, db = data[j]
            if da is None or db is None or len(db) < 2:
                return None
            matches = cv.BFMatcher().knnMatch(da, db, k=2)
            good = [(m.queryIdx, m.trainIdx) for m, n in matches if m.distance < 0.72 * n.distance]
            if len(good) < 10:
                return None
            rel = np.linalg.solve(rows[j]["c2w"], rows[i]["c2w"])
            if np.linalg.norm(rel[:3, 3]) < 1e-6:
                return None
            ia, ib = np.array(good).T
            return [
                _sampson(a[ia], b[ib], rel, k, d) for d in (distortion, np.zeros_like(distortion))
            ]

        valid = [m for m in pool.map(measure, pairs) if m is not None and np.isfinite(m).all()]
        if len(valid) >= 8:
            source, zero = map(float, np.median(valid, axis=0))
            use_source = source <= zero * 1.05
            if (source if use_source else zero) >= 2.5:
                raise ValueError(
                    f"Unreliable calibration, median Sampson errors {source:.3f}/{zero:.3f} px"
                )
            return {
                "selected": "source" if use_source else "zero",
                "valid_pairs": len(valid),
                "median_pair_sampson_px": {"source": source, "zero": zero},
            }
    # A short, textureless or stationary clip cannot support a two-view estimate.
    return {
        "selected": "source",
        "reason": "zero distortion"
        if not np.any(distortion)
        else "insufficient temporal matches, using supplied calibration",
    }


def _image_loader(paths, target):
    with Image.open(paths[0]) as first:
        size = first.size
    # Match the old JPEG decoder's native downsampling when its grid fits exactly.
    flags = {
        1: cv.IMREAD_COLOR,
        2: cv.IMREAD_REDUCED_COLOR_2,
        4: cv.IMREAD_REDUCED_COLOR_4,
        8: cv.IMREAD_REDUCED_COLOR_8,
    }
    factor = next((n for n in flags if tuple(x * n for x in target) == size), None)

    def load(i):
        with Image.open(paths[i]) as image:
            if image.size != size or image.format != "JPEG":
                raise ValueError(f"Image size or type changed at {paths[i]}")
        result = cv.imread(
            str(paths[i]), flags.get(factor, cv.IMREAD_COLOR) | cv.IMREAD_IGNORE_ORIENTATION
        )
        if result is None:
            raise ValueError(f"Cannot decode {paths[i]}")
        if factor is None:
            result = cv.resize(result, target, interpolation=cv.INTER_AREA)
        if result.shape[:2] != target[::-1]:
            raise ValueError(f"Unexpected JPEG dimensions at {paths[i]}")
        return result

    return size, load


def _rectify_camera(scene, camera, frames, root, stage, timeline, pool):
    calib = scene.calibrations[camera.name]
    if calib.distortion_mode != 0 or len(calib.distortion) not in (4, 8):
        raise ValueError(
            f"Unsupported distortion for {camera.source}, mode {calib.distortion_mode}"
        )
    extrinsic = camera_to_rig(calib.rotation, calib.translation)
    size = (camera.width, camera.height)
    rows, paths = [], []
    for f, entry in zip(scene.frames, frames):
        ref = f.images[camera.name]
        path = (root / ref.path).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Image outside the recording at frame {f.index}")
        paths.append(path)
        rig = timeline.pose_at(ref.timestamp_us)
        dest = Path("jpg") / camera.name / f"{entry['frame']:06d}.jpg"
        rows.append(
            {
                "frame": entry["frame"],
                "source_frame": f.index,
                "source_key": f.source_key,
                "camera": camera.source,
                "name": camera.name,
                "timestamp_us": ref.timestamp_us,
                "frame_ms": f.timestamp_us // 1000,
                "frame_rig": entry["frame_rig"],
                "source_path": ref.path,
                "path": dest.as_posix(),
                "width": size[0],
                "height": size[1],
                "c2w": (rig @ extrinsic).tolist(),
                "rig2world": rig.tolist(),
            }
        )

    source_size, load = _image_loader(paths, size)
    k = scale_intrinsics(calib.intrinsics, source_size, size)
    distortion = np.array(calib.distortion, dtype=float)
    audit = audit_distortion(rows, k, distortion, load, pool)
    if audit["selected"] == "zero":
        distortion = np.zeros_like(distortion)
    pinhole, maps = rectification_maps(k, distortion, size)
    offsets = [row["timestamp_us"] - frame["timestamp_us"] for row, frame in zip(rows, frames)]
    audit.update(
        source_size=list(source_size),
        resized_source_K=k.tolist(),
        D_used=distortion.tolist(),
        rectified_K=pinhole.tolist(),
        offset_us_range=[min(offsets), max(offsets)],
    )
    (stage / "jpg" / camera.name).mkdir(parents=True)

    def save(row):
        rect = cv.remap(load(row["frame"]), *maps, cv.INTER_LINEAR)
        path = stage / row["path"]
        if not cv.imwrite(str(path), rect, [cv.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(f"Cannot write {path}")
        row["K"] = pinhole.tolist()
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    list(pool.map(save, rows))
    return rows, audit


def prepare_scene(scene: SceneRecord, root: Path, output: Path, *, workers: int = 4) -> dict:
    """Rectify one inspected recording. Every image path is relative to manifest.json."""
    root = Path(root).resolve(strict=True)
    output = Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("Prepared images must be outside the recording")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a fresh geometry directory: {output}")
    if not scene.frames or not scene.cameras:
        raise ValueError("No frames or cameras")
    errors = [issue.code for issue in scene.diagnostics if issue.level == "error"]
    if errors:
        raise ValueError(f"Inspection errors must be fixed first: {sorted(set(errors))}")
    created = _now()
    origin = scene.frames[0].timestamp_us
    timeline = PoseTimeline(scene.poses, origin)
    frames = []
    for i, f in enumerate(scene.frames):
        frames.append(
            {
                "frame": i,
                "source_frame": f.index,
                "source_key": f.source_key,
                "timestamp_us": f.timestamp_us,
                "frame_rig": timeline.pose_at(f.timestamp_us).tolist(),
                "od_timestamp_us": f.od_timestamp_us,
                "od_rig": timeline.pose_at(f.od_timestamp_us).tolist()
                if f.od_timestamp_us is not None
                else None,
                "boxes": [asdict(b) for b in f.boxes] if f.boxes is not None else None,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    audit, groups = {}, {}
    with tempfile.TemporaryDirectory(prefix=".rectify-", dir=output.parent) as tmp:
        stage = Path(tmp)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for camera in scene.cameras:
                groups[camera.source], audit[camera.source] = _rectify_camera(
                    scene, camera, frames, root, stage, timeline, pool
                )
        rows = [group[i] for i in range(len(frames)) for group in groups.values()]
        manifest = {
            "schema_version": 1,
            "created_at": created,
            "updated_at": _now(),
            "recorded_at": created,
            "sequence_id": _sequence_id(scene),
            "source_sequence_id": scene.sequence_id,
            "adapter": scene.adapter,
            "camera_ids": {c.source: c.name for c in scene.cameras},
            "origin_us": origin,
            "world": "FLU at first selected reference frame, meters",
            "camera_axes": "OpenCV RDF",
            "rig_axes": "FLU",
            "od_time_basis": scene.od_time_basis,
            "audit": audit,
            "frames": frames,
            "rows": rows,
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, allow_nan=False) + "\n", encoding="utf-8"
        )
        # Publish the manifest last so an interrupted write is never marked complete.
        output.mkdir(exist_ok=True)
        (stage / "jpg").rename(output / "jpg")
        (stage / "manifest.json").rename(output / "manifest.json")
    return manifest
