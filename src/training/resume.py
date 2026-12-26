"""Plan a new run from a trusted local NuRec training checkpoint."""

from __future__ import annotations

import pickletools
import zipfile
from pathlib import Path

from ..config.training import DYNAMIC, STATIC, load_training_config
from ..pipeline.artifacts import read, write
from .recipe import RECIPE_PATHS, ncore_path


def checkpoint_progress(path: Path) -> tuple[int, int]:
    """Read the Lightning header without importing torch or unpickling model tensors."""
    progress = {}
    try:
        with zipfile.ZipFile(path) as archive:
            (header,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
            with archive.open(header) as stream:
                prefix = stream.read(4096)
        key = None
        for op, value, _ in pickletools.genops(prefix):
            if op.name in {"BINPUT", "LONG_BINPUT", "MEMOIZE"}:
                continue
            if value == "state_dict":
                break
            if key is not None and type(value) is int:
                progress[key] = value
            key = value if value in ("global_step", "epoch") else None
            if len(progress) == 2 and progress["global_step"] > 0 and progress["epoch"] >= 0:
                return progress["global_step"], progress["epoch"]
    except (zipfile.BadZipFile, ValueError, EOFError) as exc:
        raise ValueError(f"Cannot read Lightning checkpoint: {path}") from exc
    raise ValueError(f"Missing Lightning step or epoch: {path}")


def plan(run: Path, iterations: int | None):
    """Resolve only a checkpoint belonging to this run. Never fall back to step zero."""
    root = run.expanduser().resolve(strict=True)
    training = root / "training" if (root / "training/fit/request.json").is_file() else root
    fit = training / "fit"
    request = read(fit / "request.json")
    inputs = read(root / "inputs.json")
    previous = request["iterations"]
    kind = request["profile"].get("recipe", DYNAMIC)
    if (
        request["action"] != "fit"
        or kind not in RECIPE_PATHS
        or request["recipe"] != RECIPE_PATHS[kind]
        or (
            kind == STATIC
            and (
                not inputs.get("seed_ply")
                or request["native"].get("model.layers.background.initialization.path")
                != str(Path(inputs["seed_ply"]).resolve())
            )
        )
        or request["profile"]["iterations"] != previous
        or request["sequence_id"] != inputs["sequence_id"]
        or request["cameras"] != inputs["cameras"]
        or request["native"]["dataset.path"] != str(ncore_path(inputs))
        or Path(request["native"]["out_dir"]) != fit / "runs"
    ):
        raise ValueError("Training request and prepared scene do not match this run")
    candidates = list((fit / "runs").glob("*/checkpoints/last.ckpt"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one last.ckpt under {fit}, found {len(candidates)}")
    path = candidates[0]
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a local checkpoint inside the run: {path}")
    step, epoch = checkpoint_progress(path)
    target = previous if iterations is None else iterations
    if step > previous or target < previous or target <= step:
        raise ValueError(
            f"Checkpoint at {step}, previous target {previous}. "
            "Use --iterations with a larger total to extend a finished run."
        )
    artifact = training / "artifact.json"
    if artifact.exists():
        old = read(artifact)
        if old["steps"] != step or old["sequence_id"] != inputs["sequence_id"]:
            raise ValueError("Checkpoint does not match the verified artifact")
    # In step-based Lightning runs, epoch can stay at zero even after the first
    # epoch has been marked processed. Retain the previous budget on recovery.
    max_epochs = max(request["native"]["trainer.max_epochs"], epoch + 1)
    profile = load_training_config(request["profile"], {"iterations": target})
    resume = {
        "mode": "extend" if target > previous else "recover",
        "checkpoint": str(path),
        "start_step": step,
        "previous_target": previous,
        "epoch": epoch,
        "max_epochs": max_epochs + int(step == previous),
    }
    return inputs, profile, resume


def continue_training(args, output, env, *, inputs, profile, resume):
    from ..pipeline.runner import _publish_usdz
    from .train import train

    start, target = resume["start_step"], profile["iterations"]
    print(
        f"[RESUME] {inputs['sequence_id']} from step {start} to {target} using prepared NCore inputs",
        flush=True,
    )
    write(output / "inputs.json", inputs)
    training = output / "training"
    artifact = train(profile, inputs, training, env, resume=resume)
    scene = _publish_usdz(artifact, output)
    return {
        "last_stage": "usdz",
        "usdz": str(scene),
        "artifact": artifact["usdz"],
        "artifact_json": str(training / "artifact.json"),
        "start_step": start,
        "steps": artifact["steps"],
        "mode": resume["mode"],
    }
