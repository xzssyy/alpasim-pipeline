"""Shared input provenance checks usable by CPU preflight without NumPy or NVIDIA."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol


class PointCloudProvider(Protocol):
    """A future provider must align its points and labels to the same local metric world."""

    def fuse(self, manifest: Path, labels: Path | None, output: Path, *, workers: int = 4) -> dict:
        """Write an initialization PLY and its provenance and return the verification report."""


def point_cloud_provider(source: str) -> PointCloudProvider:
    if source != "visual":
        raise ValueError(
            f"Point cloud source {source!r} is unavailable. Only visual fusion is implemented."
        )
    from . import fusion

    return fusion


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def write_report(path: Path, data: dict) -> dict:
    """Publish the completion marker after all heavy files have passed their checks."""
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    report = dict(data, created_at=stamp, updated_at=stamp, recorded_at=stamp, verified=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    temporary.rename(path)
    return report


def fresh(output: Path, *names: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (output / name).exists() or (output / name).is_symlink():
            raise FileExistsError(f"Refusing to overwrite {output / name}")


def prepared(manifest: Path) -> tuple[list[dict], dict]:
    """Validate frame-major order before assigning index-addressed segmentation labels."""
    manifest = Path(manifest).resolve(strict=True)
    raw = manifest.read_bytes()
    data = json.loads(raw)
    seq, cameras, rows = data["sequence_id"], data["camera_ids"], data["rows"]
    if not seq or Path(seq).name != seq or seq in (".", ".."):
        raise ValueError("Invalid sequence name")
    names = list(cameras.values())
    if not names or len(set(names)) != len(names) or not rows or len(rows) % len(names):
        raise ValueError("Incomplete camera set in rectification manifest")
    sources = list(cameras)
    image_hash = hashlib.sha256()
    sizes, clocks = {}, {}
    for i, row in enumerate(rows):
        frame, column = divmod(i, len(names))
        name = names[column]
        if (row["frame"], row["camera"], row["name"]) != (frame, sources[column], name):
            raise ValueError(
                f"Unexpected camera or frame at manifest row {i}, expected {frame}/{name}"
            )
        size = row["height"], row["width"]
        if any(type(x) is not int or x < 1 for x in size) or size != sizes.setdefault(name, size):
            raise ValueError(f"Inconsistent target dimensions for {name}")
        if type(row["timestamp_us"]) is not int or row["timestamp_us"] <= clocks.get(name, 0):
            raise ValueError(f"Invalid clock at row {i} for {name}")
        clocks[name] = row["timestamp_us"]
        image = (manifest.parent / row["path"]).resolve(strict=True)
        if (
            Path(row["path"]).is_absolute()
            or not image.is_relative_to(manifest.parent)
            or not image.is_file()
        ):
            raise ValueError(f"Image must be inside the prepared scene at row {i}")
        image_digest = digest(image)
        if row.get("sha256") != image_digest:
            raise ValueError(f"JPEG checksum mismatch at manifest row {i}")
        image_hash.update(bytes.fromhex(image_digest))
        row["path"] = str(image)
    provenance = {
        "sequence_id": seq,
        "cameras": names,
        "images": len(rows),
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "images_sha256": image_hash.hexdigest(),
    }
    return rows, provenance


def check_report(path: Path, expected: dict) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing completion report {path}")
    report = json.loads(path.read_bytes())
    if report.get("verified") is not True:
        raise ValueError(f"Incomplete stage at {path}")
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"{path.name} does not match {key}, regenerate inputs")
    return report


def load_labels(path: Path, rows: list[dict], provenance: dict):
    import numpy as np

    path = Path(path)
    report = check_report(
        path.parent / "inference.json", {**provenance, "labels_sha256": digest(path)}
    )
    labels = np.load(path, mmap_mode="r", allow_pickle=False)
    shape = (len(rows), max(r["height"] for r in rows), max(r["width"] for r in rows))
    if labels.shape != shape or labels.dtype != np.uint8:
        raise ValueError(f"Expected uint8 segmentation labels of shape {shape}")
    if labels.max() >= 19:
        raise ValueError("Segmentation outside the 19-class Cityscapes range")
    return labels, report


def validate_inputs(inputs: dict) -> dict:
    """Reject artifacts copied from another scene or changed after readback."""
    _, source = prepared(Path(inputs["manifest"]))
    seq = source["sequence_id"]
    if inputs["sequence_id"] != seq or list(inputs["cameras"]) != source["cameras"]:
        raise ValueError("Training sequence and camera order must match the manifest")
    ncore = Path(inputs["ncore"])
    if not ncore.is_dir():
        if ncore.name != f"{seq}.ncore4.json":
            raise ValueError("NCore metadata filename does not match sequence")
        ncore = ncore.parent
    if inputs.get("seed_ply"):
        seed = Path(inputs["seed_ply"])
        if seed.name != "seed.ply" or inputs.get("fused_ply"):
            raise ValueError("Static 3DGUT requires a separate seed.ply")
        check_report(
            ncore / "verification.json",
            {
                "sequence_id": seq,
                "manifest_sha256": source["manifest_sha256"],
                "camera_only": True,
                "od_tracks": 0,
                "ncore_sha256": digest(ncore / f"{seq}.ncore4.json"),
                "store_sha256": digest(ncore / f"{seq}.ncore4.zarr.itar"),
            },
        )
        cloud = check_report(
            seed.parent / "fusion.json",
            {
                **source,
                "ply_sha256": digest(seed),
                "labels_sha256": None,
                "voxel_m": 0.06,
            },
        )
        if cloud.get("points", 0) < 4:
            raise ValueError("Incomplete Gaussian seed")
        return inputs
    shard = ncore / f"{seq}.aux.sseg.zarr.itar"
    semantic = check_report(
        ncore / "semantics.json",
        {
            **source,
            "shard_sha256": digest(shard),
            "ncore_sha256": digest(ncore / f"{seq}.ncore4.json"),
            "store_sha256": digest(ncore / f"{seq}.ncore4.zarr.itar"),
        },
    )
    fused = Path(inputs["fused_ply"])
    if fused.resolve() != (ncore / "fusion/fused_004.ply").resolve():
        raise ValueError("NuRec expects fusion/fused_004.ply beside its NCore store")
    cloud = check_report(
        fused.parent / "fusion.json",
        {**source, "ply_sha256": digest(fused), "labels_sha256": semantic["labels_sha256"]},
    )
    if cloud.get("road_points", 0) < 1 or cloud.get("points", 0) < cloud["road_points"]:
        raise ValueError("No verified road points in the visual cloud")
    return inputs
