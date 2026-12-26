"""Compose an auditable NuRec override set before invoking NuRec's own parser."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from ..config.training import DYNAMIC, STATIC, load_training_config
from ..environment.nurec_runtime import STATIC_3DGUT, VISUAL
from .schedule import check_schedule, checkpoint_interval, scaled_schedule, static_schedule

RECIPE_PATHS = {DYNAMIC: VISUAL, STATIC: STATIC_3DGUT}
DEFAULT_CAMERAS = ["camera_front", "camera_left", "camera_right", "camera_rear"]
ADVANCED_KEYS = {
    "densify_start": (
        "model.strategy.add.start_iteration",
        "model.strategy.relocate.start_iteration",
    ),
    "densify_end": ("model.strategy.add.end_iteration", "model.strategy.relocate.end_iteration"),
    "densify_interval": ("model.strategy.add.frequency", "model.strategy.relocate.frequency"),
    "max_gaussians": ("model.strategy.add.max_n_gaussians",),
    "checkpoint_interval": ("checkpoint.every_n_train_steps",),
    "train_workers": ("datamodule.train_num_workers",),
    "val_workers": ("datamodule.val_num_workers",),
    "log_interval": ("trainer.log_every_n_steps",),
}


def timestamp() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def ncore_path(inputs: dict) -> Path:
    path = Path(inputs["ncore"]).expanduser().resolve()
    if path.name.endswith(".ncore4.json"):
        return path
    seq = inputs.get("sequence_id")
    if not isinstance(seq, str) or not seq or Path(seq).name != seq:
        raise ValueError("A recording name is required with an NCore directory")
    return path / f"{seq}.ncore4.json"


def validate_training_inputs(inputs: dict, *, static=False) -> None:
    """Require a verified NCore export and the matching kind of initializer."""
    from ..data.inputs import digest, validate_inputs

    required = [
        "sequence_id",
        "manifest",
        "ncore",
        "seed_ply" if static else "fused_ply",
        "cameras",
    ]
    missing = [k for k in required if not inputs.get(k)]
    if missing:
        raise ValueError(f"Missing training inputs: {', '.join(missing)}")
    path = ncore_path(inputs)
    if not path.is_file():
        raise ValueError(f"Missing NCore metadata: {path}")
    check = path.parent / "verification.json"
    if not check.is_file():
        raise ValueError(f"Missing NCore readback: {check}")
    report = json.loads(check.read_bytes())
    if report.get("verified") is not True or report.get("sequence_id") != inputs["sequence_id"]:
        raise ValueError("NCore readback failed or belongs to a different scene")
    if not static and report.get("dynamic_ready") is not True:
        raise ValueError(f"Dynamic OD inputs incomplete: {report.get('dynamic_issues', [])}")
    if report.get("manifest_sha256") != digest(Path(inputs["manifest"])):
        raise ValueError("NCore was read back with a different manifest")
    if set(report.get("cameras", {})) != set(inputs["cameras"]):
        raise ValueError("NCore camera set differs from prepared cameras")
    validate_inputs(inputs)


def _format_arg(key: str, value) -> str:
    # Hydra accepts ++ for both defaults and keys supplied only by the schema.
    # Pass an argv list, never a shell expression. Quoting also protects spaces.
    return (
        f"++{key}={json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False)}"
    )


def resolve_recipe(
    config,
    inputs=None,
    *,
    output=None,
    overrides=None,
    environment=None,
    validate_inputs=False,
    official=False,
    resume=None,
) -> dict:
    """Return a portable preview or request an additional official CPU parse."""
    profile = load_training_config(config, overrides)
    static = profile["recipe"] == STATIC
    steps = profile["iterations"]
    inputs = inputs or {}
    if inputs.get("fused_ply" if static else "seed_ply"):
        raise ValueError(
            "Training recipe does not match prepared inputs. Prepare this recipe again."
        )
    if validate_inputs:
        validate_training_inputs(inputs, static=static)
    root = Path(output).resolve() if output else None
    known = inputs.get("cameras") or DEFAULT_CAMERAS
    cameras = profile["cameras"] or list(known)
    if (
        not cameras
        or len(set(cameras)) != len(cameras)
        or not all(isinstance(c, str) and c for c in cameras)
    ):
        raise ValueError("Expected distinct logical camera names")
    if not set(cameras) <= set(known):
        raise ValueError(f"Unknown training cameras: {sorted(set(cameras) - set(known))}")
    if inputs.get("ncore") and list(cameras) != list(known):
        raise ValueError(
            "Camera selection changed. Prepare the scene with the same training profile first."
        )
    front = "camera_front" if "camera_front" in cameras else cameras[0]
    if official and (root is None or not inputs.get("ncore")):
        raise ValueError("Official parsing requires a report directory and an NCore path")
    values = static_schedule(steps) if static else scaled_schedule(steps)
    sources = dict.fromkeys(values, "schedule")
    fixed = {
        "mode": "train",
        "trainer.world_size": 1,
        "trainer.num_nodes": 1,
        "trainer.device_count": 1,
        "trainer.max_epochs": 1,
        "trainer.training_step_scaling_factor": 1.0,
        "trainer.batch_size_scaling_factor": 1.0,
        "datamodule.train_batch_size": 1,
        "checkpoint.strip_optimizer": False,
        "checkpoint.save_on_train_epoch_end": True,
        "checkpoint.artifact.enabled": True,
        "dataset.camera_ids": cameras,
        "dataset.val_camera_ids": cameras if static else [front],
        "dataset.train_camera_ids": cameras,
        "dataset.lidar_ids": [],
        "dataset.train_lidar_ids": [],
        "dataset.use_real_lidar_rays": False,
        "dataset.aux_data": not static,
        "dataset.camera_mask_sources": ["dataset"],
        "dataset.show_progress_bars": False,
        "seed": profile["seed"],
    }
    groups = []
    if static:
        groups.append("model/gaussians/initialization@model.layers.background.initialization=ply")
        fixed["model.layers.background.initialization.translate_world_to_nurec"] = True
        fixed["dataset.valid_measurements_method"] = "EGO"
        fixed["checkpoint.artifact.firing_patterns.enabled"] = False
        if inputs.get("seed_ply"):
            fixed["model.layers.background.initialization.path"] = str(
                Path(inputs["seed_ply"]).resolve()
            )
        elif inputs.get("ncore"):
            raise ValueError("Static 3DGUT requires the prepared seed_ply")
    else:
        fixed["dataset.cuboid_tracks_params.track_label_sources"] = ["GT_ANNOTATION"]
    # A monitored metric can defer mid-epoch saves. Preserve the original
    # NuRec epoch-end policy for fresh, final-only fits.
    periodic = profile["advanced"].get("checkpoint_interval") or profile["native"].get(
        "checkpoint.every_n_train_steps"
    )
    if periodic or resume:
        fixed["checkpoint.monitor"] = None
        fixed["checkpoint.save_top_k"] = 0
    if resume:
        # Lightning counts previously completed epochs. max_steps remains absolute.
        fixed["trainer.max_epochs"] = resume["max_epochs"]
        fixed["resume"] = resume["checkpoint"]
        fixed["resume_weights_only"] = False
    if inputs.get("ncore"):
        fixed["dataset.path"] = str(ncore_path(inputs))
    if root:
        fixed["out_dir"] = str(root / "runs")
    values.update(fixed)
    sources.update(dict.fromkeys(fixed, "basic"))
    explicit = set(fixed)
    for name, value in profile["advanced"].items():
        if value is not None:
            for key in ADVANCED_KEYS[name]:
                values[key] = value
                sources[key] = f"advanced.{name}"
                explicit.add(key)
    for key, value in profile["native"].items():
        if key in explicit and (type(value) is not type(values[key]) or values[key] != value):
            raise ValueError(
                f"Conflicting {key}: {sources[key]}={values[key]!r}, native.{key}={value!r}"
            )
        # The orchestrator owns run paths, provenance and the producer selection.
        if (
            key
            in (
                "resume",
                "resume_weights_only",
                "out_dir",
                "dataset.path",
                "model.layers.background.initialization.path",
            )
            or key.endswith(".point_cloud_path")
            or key.startswith("in_process_")
        ):
            raise ValueError(f"Managed field cannot be supplied in native: {key}")
        if key in ("trainer.max_steps", "dataset.n_samples_per_epoch") and value != steps:
            raise ValueError(f"Conflicting iterations={steps} and native.{key}={value!r}")
        if any(k.startswith(key + ".") or key.startswith(k + ".") for k in values):
            raise ValueError(f"Native {key} would replace a managed subtree")
        values[key] = value
        sources[key] = f"native.{key}"
    interval_key = "checkpoint.every_n_train_steps"
    requested = values[interval_key]
    actual = checkpoint_interval(steps, requested)
    if actual != requested:
        sources[interval_key] += " (adjusted to divide total steps)"
        values[interval_key] = actual
    check_schedule(values, steps, static=static)
    # Historical fits end after one complete epoch. An explicit step cap
    # is necessary for continuation, which can span more than one epoch.
    if not periodic and not resume and "trainer.max_steps" not in profile["native"]:
        values["trainer.max_steps"] = -1
        sources["trainer.max_steps"] = "one complete epoch"
    for key, minimum in [
        ("model.strategy.add.max_n_gaussians", 1),
        ("datamodule.train_num_workers", 0),
        ("datamodule.val_num_workers", 0),
        ("trainer.log_every_n_steps", 1),
    ]:
        if key in values and (type(values[key]) is not int or values[key] < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    # Hydra also interpolates the raw trainer mapping into the traffic-light
    # time embedding. Leave schema-only defaults out of that mapping, just
    # like the original single-epoch command. The worker checks the typed values.
    implicit = set()
    if not static and values["trainer.max_steps"] == -1:
        implicit = {"trainer.max_steps", "trainer.device_count"}
    stamp = timestamp()
    result = {
        "created_at": stamp,
        "updated_at": stamp,
        "recorded_at": stamp,
        "iterations": steps,
        "recipe": RECIPE_PATHS[profile["recipe"]],
        "sequence_id": inputs.get("sequence_id"),
        "cameras": cameras,
        "front": front,
        "checkpoint_requested": requested,
        "checkpoint_interval": actual,
        "profile": profile,
        "native": values,
        "sources": sources,
        "args": groups
        + [_format_arg(key, value) for key, value in values.items() if key not in implicit],
        "inputs_verified": bool(validate_inputs),
        "official": False,
    }
    if resume:
        result["continuation"] = resume
    if root:
        root.mkdir(parents=True, exist_ok=True)
        for name in ("resolved.yaml", "overrides.json", "official.yaml", "request.json"):
            if (root / name).exists():
                raise FileExistsError(f"Choose a new recipe directory: {root}")
        if official:
            from .nurec import run_worker

            run_worker("check", result, root, environment)
            result["official"] = True
        with (root / "resolved.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(result, stream, sort_keys=False)
        with (root / "overrides.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {key: {"source": sources[key], "value": val} for key, val in values.items()},
                stream,
                indent=2,
            )
            stream.write("\n")
    return result
