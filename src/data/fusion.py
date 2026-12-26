"""Triangulate metric RGB points with optional semantic labels from rectified camera sequences."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .inputs import digest, fresh, load_labels, prepared, write_report

VOXEL_M = 0.04


def _read(row, *, color=False):
    import cv2 as cv

    image = cv.imread(row["path"], cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE)
    if image is None or image.shape[:2] != (row["height"], row["width"]):
        raise ValueError(f"Invalid calibrated image {row['path']}")
    return image


def _track(source, target, points):
    import cv2 as cv
    import numpy as np

    params = {
        "winSize": (21, 21),
        "maxLevel": 4,
        "criteria": (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 18, 0.015),
    }
    dest, status, residual = cv.calcOpticalFlowPyrLK(source, target, points, None, **params)
    back, valid, _ = cv.calcOpticalFlowPyrLK(target, source, dest, None, **params)
    h, w = target.shape
    keep = (
        (status.ravel() > 0)
        & (valid.ravel() > 0)
        & (residual.ravel() < 22)
        & (np.linalg.norm(points - back, axis=1) < 0.85)
    )
    keep &= (dest[:, 0] > 3) & (dest[:, 1] > 3) & (dest[:, 0] < w - 4) & (dest[:, 1] < h - 4)
    return dest, keep


def _triplet(indices, images, rows, proj, centers, masks):
    import cv2 as cv
    import numpy as np

    i, j, k = indices
    p = cv.goodFeaturesToTrack(images[i], 4500, 0.003, 5, blockSize=5)
    if p is None:
        return None
    p = p.reshape(-1, 2)
    q, good = _track(images[i], images[j], p)
    p, q = p[good], q[good]
    if len(p) < 5:
        return None
    r, good = _track(images[j], images[k], q)
    p, q, r = (u[good] for u in (p, q, r))
    if len(p) < 5:
        return None

    # Withhold the middle camera pose from triangulation. It independently
    # checks the match and supplies the observed color and semantic class.
    world = cv.triangulatePoints(proj[i], proj[k], p.T.astype(float), r.T.astype(float)).T
    finite = np.isfinite(world).all(axis=1) & (np.abs(world[:, 3]) > 1e-8)
    p, q, r = (u[finite] for u in (p, q, r))
    world = world[finite]
    world /= world[:, 3:]
    first = world[:, :3] - centers[i]
    last = world[:, :3] - centers[k]
    d0, d1 = np.linalg.norm(first, axis=1), np.linalg.norm(last, axis=1)
    cos = np.sum(first * last, axis=1) / np.maximum(d0 * d1, 1e-12)
    keep = (cos < np.cos(np.deg2rad(1.1))) & (d0 < 75) & (d1 < 75)
    errors = []
    for n, obs in zip((i, j, k), (p, q, r)):
        pixel = world @ proj[n].T
        depth = pixel[:, 2:]
        err = np.linalg.norm(pixel[:, :2] / np.maximum(depth, 1e-8) - obs, axis=1)
        keep &= (depth[:, 0] > 0.8) & (err < 1.8)
        errors.append(err)
    if not keep.any():
        return None
    colors = _read(rows[j], color=True)
    u, v = np.rint(q[keep]).astype(int).T
    rgb_class = colors[v, u, ::-1]
    if masks is not None:
        rgb_class = np.column_stack((rgb_class, masks[j, v, u]))
    return world[keep, :3], rgb_class, np.stack(errors, axis=1)[keep]


def _cloud(rows, labels, names, pool):
    from functools import partial

    import numpy as np

    samples, counts = [], {}
    for column, name in enumerate(names):
        camera_rows = rows[column :: len(names)]
        poses = np.array([r["c2w"] for r in camera_rows], dtype=float)
        intrinsics = np.array([r["K"] for r in camera_rows], dtype=float)
        projection = intrinsics @ np.linalg.inv(poses)[:, :3, :]
        if not np.isfinite(projection).all():
            raise ValueError(f"Invalid camera projection for {name}")
        images = list(pool.map(_read, camera_rows))
        # Side views have a narrower temporal overlap. A short clip can use
        # stride one even on the front camera when larger triplets do not fit.
        steps = (1, 2, 4) if name in ("camera_left", "camera_right") else (2, 4, 7)
        if len(camera_rows) < 5:
            steps = (1,)
        jobs = (
            (i, i + step, i + 2 * step)
            for step in steps
            for i in range(0, len(images) - 2 * step, 3)
        )
        compute = partial(
            _triplet,
            images=images,
            rows=camera_rows,
            proj=projection,
            centers=poses[:, :3, 3],
            masks=None if labels is None else labels[column :: len(names)],
        )
        matches = [match for match in pool.map(compute, jobs) if match is not None]
        counts[name] = sum(len(x[0]) for x in matches)
        samples.extend(matches)
        del compute, images
    if not samples:
        raise ValueError("Visual fusion needs texture and parallax in at least three frames")
    xyz, rgb_class, errors = (np.concatenate(parts) for parts in zip(*samples))
    # Select the point with the smallest worst-view reprojection error per voxel.
    order = np.argsort(errors.max(axis=1), kind="stable")
    voxel = 0.06 if labels is None else VOXEL_M
    _, first = np.unique(np.floor(xyz[order] / voxel).astype(np.int64), axis=0, return_index=True)
    best = order[first]
    return (
        xyz[best].astype(np.float32),
        rgb_class[best],
        {
            "accepted_by_camera": counts,
            "voxel_m": voxel,
            "middle_reprojection_px_p95": float(np.percentile(errors[best, 1], 95)),
        },
    )


def _write_ply(path: Path, points, rgb_class) -> dict:
    import numpy as np

    n = len(points)
    if n == 0 or points.shape != (n, 3) or not np.isfinite(points).all():
        raise ValueError("Expected nonempty finite XYZ points")
    if rgb_class.shape != (n, 4) or rgb_class.dtype != np.uint8 or rgb_class[:, 3].max() >= 19:
        raise ValueError("Expected RGB and Cityscapes segment IDs per point")
    counts = np.bincount(rgb_class[:, 3], minlength=19).tolist()
    if counts[0] == 0:
        raise ValueError("Visual fusion produced no road points")
    data = np.empty(n, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("segment_id", "u1")])
    data["xyz"], data["rgb"], data["segment_id"] = points, rgb_class[:, :3], rgb_class[:, 3]
    if not np.isfinite(data["xyz"]).all():
        raise ValueError("Coordinates overflowed float32")
    with path.open("xb") as stream:
        stream.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "property uchar segment_id\nend_header\n"
            ).encode("ascii")
        )
        data.tofile(stream)
    return {"points": n, "road_points": counts[0], "segments": counts}


def _write_seed(path, points, colors, workers):
    """Encode the original 3DGUT direct Gaussian initializer, not a semantic PLY."""
    import numpy as np
    from scipy.spatial import cKDTree

    n = len(points)
    if n < 4 or colors.shape != (n, 3):
        raise ValueError("Static initialization needs at least four RGB points")
    distances, _ = cKDTree(points).query(points, k=4, workers=workers)
    # Use the RMS distance to three neighbours, bounded for near and far surfaces.
    sigma = np.clip(np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)) * 0.68, 0.024, 0.48)
    data = np.zeros((n, 14), dtype="<f4")
    data[:, :3] = points
    data[:, 3:6] = (colors.astype(float) / 255 - 0.5) / 0.28209479177387814
    data[:, 6] = np.log(0.35 / 0.65)
    data[:, 7:10] = np.log(sigma)[:, None]
    data[:, 10] = 1  # Identity quaternion in wxyz order.
    if not np.isfinite(data).all():
        raise ValueError("Non-finite Gaussian seed")
    names = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    with path.open("xb") as stream:
        stream.write(b"ply\nformat binary_little_endian 1.0\ncomment visual SfM in metric FLU\n")
        stream.write(f"element vertex {n}\n".encode("ascii"))
        for key in names.split():
            stream.write(f"property float {key}\n".encode("ascii"))
        stream.write(b"end_header\n")
        data.tofile(stream)
    return {"points": n}


def fuse(manifest: Path, labels: Path | None, output: Path, *, workers=4) -> dict:
    """Build a camera-only Gaussian seed or a semantic road cloud."""
    import cv2 as cv

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    rows, source = prepared(manifest)
    masks, metadata = (None, {}) if labels is None else load_labels(labels, rows, source)
    output = Path(output)
    ply = output / ("seed.ply" if labels is None else "fused_004.ply")
    temp = ply.with_suffix(".partial")
    fresh(output, "fusion.json", ply.name, temp.name)
    previous = cv.getNumThreads()
    try:
        cv.setNumThreads(1)
        with ThreadPoolExecutor(workers) as pool:
            points, colors, stats = _cloud(rows, masks, source["cameras"], pool)
    finally:
        cv.setNumThreads(previous)
    verified = (
        _write_seed(temp, points, colors, workers)
        if labels is None
        else _write_ply(temp, points, colors)
    )
    temp.rename(ply)
    return write_report(
        output / "fusion.json",
        {
            **source,
            **stats,
            **verified,
            "provider": "visual",
            "labels_sha256": metadata.get("labels_sha256"),
            "ply_sha256": digest(ply),
            "assumption": "Static local world in metres. Moving tracks can survive reprojection filtering.",
        },
    )
