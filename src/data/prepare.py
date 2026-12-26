"""Build one verified training input bundle from a recording, without starting a fit."""

from __future__ import annotations

import shutil
import sys
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from ..config.training import STATIC, load_training_config
from ..environment.runtime import launch
from ..pipeline.artifacts import cached, files, fingerprint, read, sha256, write
from . import create_adapter
from .inspection import save_reports, summarize


def dependencies(environment):
    """Record toolchain changes without placing environment credentials in keys."""
    versions = {"python": sys.version, "environment": environment}
    for name in ("numpy", "scipy", "Pillow", "opencv-python", "opencv-python-headless", "PyYAML"):
        try:
            versions[name] = package_version(name)
        except PackageNotFoundError:
            continue
    for name in ("env_script", "segmentation_python", "nurec_python"):
        if environment.get(name) and Path(environment[name]).is_file():
            versions[name] = sha256(environment[name])
    if environment.get("nurec_root"):
        base = Path(environment["nurec_root"]) / "app/run.runfiles/_main"
        for relative in ("_run.venv/bin/python3", "nurec/__init__.py", "nurec/config/parse.py"):
            if (base / relative).is_file():
                versions[relative] = sha256(base / relative)
    return fingerprint(versions)


def prepare(
    config,
    profile,
    output,
    environment,
    *,
    until="geometry",
    cache=None,
    workers=4,
    batch_size=4,
    device="cpu",
    cpu_only=False,
):
    """Prepare calibrated images, NCore data, semantic labels and visual road points."""
    from .rectify import prepare_scene

    if until not in {"geometry", "ncore", "inputs"}:
        raise ValueError(f"Unsupported preparation target: {until}")
    if device not in {"cpu", "cuda"} or workers < 1 or batch_size < 1:
        raise ValueError("Invalid worker count, batch size or segmentation device")
    training = load_training_config(profile)
    static = training["recipe"] == STATIC
    if not static and cpu_only and until == "inputs" and device != "cpu":
        raise ValueError("CPU-only mode cannot run segmentation on CUDA")
    if training["cameras"]:
        available = {camera.name: camera for camera in config.cameras}
        missing = set(training["cameras"]) - available.keys()
        if missing:
            raise ValueError(f"Unknown training cameras: {sorted(missing)}")
        config = replace(config, cameras=tuple(available[name] for name in training["cameras"]))
    reader = create_adapter(config)
    root = reader.sequence_path()
    output = Path(output).resolve()
    storage = Path(cache or output / "cache").resolve()
    if any(p.is_relative_to(config.root) for p in (output, storage)):
        raise ValueError("Output and cache must be outside the input dataset")
    scene = reader.read_sequence()
    report = summarize(scene)
    save_reports(scene, report, output / "inspection")
    if report["errors"]:
        raise ValueError("Inspection failed. See inspection/inspection.json")
    tools = dependencies(environment)
    stages = {}

    def stage(name, key, fn):
        print(f"[PREPARE] Starting {name}", flush=True)
        path, reused = cached(storage, name, [tools, key], fn)
        print(f"[PREPARE] Completed {name}. Cache reused={reused}", flush=True)
        stages[name] = {"path": str(path), "reused": reused}
        write(output / "stages.json", {"stages": stages})
        return path

    # Hash each selected file as well as parsed metadata: reusing a filename
    # must never authorize stale rectification after the underlying bytes change.
    sources = {im.path: sha256(root / im.path) for f in scene.frames for im in f.images.values()}
    identity = fingerprint([asdict(scene), sources])
    geometry = stage(
        "geometry", identity, lambda dst: prepare_scene(scene, root, dst, workers=workers)
    )
    manifest = geometry / "manifest.json"
    data = read(manifest)
    key = sha256(manifest)
    inputs = {
        "sequence_id": data["sequence_id"],
        "source_fingerprint": identity,
        "manifest": str(manifest),
        "cameras": list(data["camera_ids"].values()),
        "until": until,
    }

    def worker(action, **kwargs):
        launch(
            action,
            dict(
                manifest=str(manifest),
                **{k: str(v) if isinstance(v, Path) else v for k, v in kwargs.items()},
            ),
            environment,
            output / "runtime",
        )

    if until in {"ncore", "inputs"}:
        base = stage(
            "ncore", [key, static], lambda p: worker("ncore", output=p, camera_only=static)
        )
        verification = read(base / "verification.json")
        if not verification["verified"] or verification["manifest_sha256"] != key:
            raise ValueError("Invalid NCore readback")
        inputs["ncore"] = str(base)
        if until == "inputs" and not static and not verification["dynamic_ready"]:
            raise ValueError(
                f"Incomplete annotations for dynamic training: {verification['dynamic_issues']}"
            )
    if until == "inputs":
        from .inputs import point_cloud_provider, validate_inputs

        provider = point_cloud_provider(training["point_cloud"])

        if static:
            seed = stage("seed", key, lambda p: provider.fuse(manifest, None, p, workers=workers))
            inputs["seed_ply"] = str(seed / "seed.ply")
            validate_inputs(inputs)
            return write(output / "inputs.json", inputs)

        missing = [
            k for k in ("segmentation_python", "segmentation_weights") if not environment.get(k)
        ]
        if missing:
            raise ValueError(
                "Set " + ", ".join(missing) + " in the environment profile for SegFormer"
            )
        weights = Path(environment["segmentation_weights"])
        if not weights.is_dir():
            raise ValueError(f"Missing SegFormer weights: {weights}")
        segment_key = [key, files(weights), device, batch_size]
        labels = (
            stage(
                "labels",
                segment_key,
                lambda p: worker(
                    "segment", output=p, weights=weights, device=device, batch_size=batch_size
                ),
            )
            / "labels.npy"
        )

        def visual(dst):
            # Semantic shards and fusion are added to a copy. The verified
            # NCore-only cache must remain immutable for other consumers.
            shutil.copytree(base, dst, dirs_exist_ok=True)
            worker("semantics", labels=labels, ncore=dst)
            provider.fuse(manifest, labels, dst / "fusion", workers=workers)

        ncore = stage("visual", [key, files(base), files(labels.parent)], visual)
        inputs.update(
            ncore=str(ncore), labels=str(labels), fused_ply=str(ncore / "fusion/fused_004.ply")
        )
        validate_inputs(inputs)
    return write(output / "inputs.json", inputs)
