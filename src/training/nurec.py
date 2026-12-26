"""Run NuRec once in a new directory. Never infer success from an old file."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from ..environment.nurec_runtime import run_nurec
from .recipe import resolve_recipe, timestamp


def run_worker(action: str, recipe: dict, output: Path, environment: dict) -> None:
    if action not in {"check", "fit"}:
        raise ValueError(f"Unknown NuRec action: {action}")
    request = output / "request.json"
    with request.open("x", encoding="utf-8") as stream:
        json.dump({**recipe, "action": action}, stream, indent=2, allow_nan=False)
    run_nurec(
        Path(__file__).with_name("worker.py"),
        [str(request)],
        environment,
        output,
        gpu=action == "fit",
    )


def _validate_artifacts(output: Path, steps: int, expected: int) -> tuple[Path, Path]:
    if type(steps) is not int or steps != expected:
        raise RuntimeError(f"Expected {expected} steps, observed {steps}")
    artifacts = list((output / "runs").glob("*/artifacts/last.usdz"))
    if len(artifacts) != 1:
        raise RuntimeError(f"Expected exactly one new last.usdz, found {len(artifacts)}")
    usdz = artifacts[0]
    if usdz.resolve() != usdz or not zipfile.is_zipfile(usdz):
        raise RuntimeError("Invalid or linked training artifact")
    with zipfile.ZipFile(usdz) as archive:
        if not archive.namelist() or archive.testzip() is not None:
            raise RuntimeError("Empty or corrupt USDZ")
    from PIL import Image

    frames = list((output / "smoke").rglob("*.png"))
    if len(frames) != 1 or frames[0].resolve() != frames[0]:
        raise RuntimeError("Expected one new smoke PNG")
    with Image.open(frames[0]) as image:
        image.load()
        if image.format != "PNG" or not any(
            lo != hi for lo, hi in image.convert("RGB").getextrema()
        ):
            raise RuntimeError("Invalid or uniform smoke render")
    return usdz, frames[0]


def fit(inputs, recipe, output, *, environment=None, backend=None) -> dict:
    """Execute a fresh fit. An injected test backend receives (inputs, recipe, output)."""
    root = Path(output).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Fit requires a fresh directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    # Rebuild from the profile to bind the exact input and output paths.
    # A separate CPU fixture backend needs no NVIDIA inputs or GPU.
    bound = resolve_recipe(
        recipe["profile"],
        inputs,
        output=root,
        validate_inputs=backend is None,
        resume=recipe.get("continuation"),
    )
    if bound["iterations"] != recipe["iterations"]:
        raise ValueError("Resolved recipe differs from the selected training profile")
    if backend is None:
        scene = json.loads(Path(inputs["manifest"]).read_bytes())
        bound["frame_index"] = len(scene["frames"]) // 2
        run_worker("fit", bound, root, environment)
        observed = json.loads((root / "observed.json").read_bytes())
    else:
        observed = backend(inputs, bound, root)
    actual = observed.get("steps")
    artifact, smoke = _validate_artifacts(root, actual, bound["iterations"])
    stamp = timestamp()
    result = {
        "created_at": stamp,
        "updated_at": stamp,
        "recorded_at": stamp,
        "status": "pending_reader",
        "sequence_id": inputs.get("sequence_id"),
        "steps": actual,
        "usdz": str(artifact),
        "smoke": str(smoke),
        "lpips": None,
        "backend": "nurec" if backend is None else "test",
    }
    if "continuation" in bound:
        result["continuation"] = bound["continuation"]
    with (root / "fit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result
