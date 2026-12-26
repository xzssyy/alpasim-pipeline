"""Validate a prepared scene, run NuRec, then verify the exported USDZ with AlpaSim."""

from ..pipeline.artifacts import read, write
from ..simulation.reader import verify
from .recipe import ncore_path, resolve_recipe


def check(profile, inputs, output, environment, *, official=False):
    """Accept a schedule preview or a complete bundle from data.prepare."""
    if inputs is not None and inputs.get("until") != "inputs" and not inputs.get("fused_ply"):
        raise ValueError("Use prepare --until inputs before validating a training input bundle")
    if official and (not inputs or not inputs.get("ncore")):
        raise ValueError("Official parsing requires prepared NCore inputs")
    return resolve_recipe(
        profile,
        inputs,
        output=output,
        environment=environment,
        validate_inputs=bool(inputs),
        official=official,
    )


def train(profile, inputs, output, environment, *, resume=None):
    from .nurec import fit

    # Reject partial data before looking up NCore files or starting a GPU process.
    print("[TRAIN] Validating inputs and the NuRec recipe", flush=True)
    if resume:
        # The GPU worker also parses and checks the bound recipe before fitting.
        recipe = resolve_recipe(profile, inputs, resume=resume)
    else:
        recipe = check(profile, inputs, output / "configuration", environment, official=True)
    expected = read(ncore_path(inputs).parent / "verification.json")
    print("[TRAIN] Starting optimization, USDZ export and a test render", flush=True)
    result = fit(inputs, recipe, output / "fit", environment=environment)
    print("[VERIFY] Reading the USDZ with AlpaSim", flush=True)
    report = verify(result["usdz"], output / "verification", environment, expected)
    if report["scene_id"] != inputs["sequence_id"]:
        raise ValueError("Mismatched scene after training")
    return write(output / "artifact.json", dict(result, status="verified", sha256=report["sha256"]))
