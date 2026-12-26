"""Compose the same public stages as the CLI for a complete run."""

import errno
import os
import shutil
from pathlib import Path

from ..data.prepare import prepare
from ..simulation.closed_loop import check_driver_environment, drive, step_count
from ..simulation.reader import verify
from ..simulation.replay import replay
from ..training.compat import exposure_interval
from ..training.recipe import ncore_path
from ..training.train import check, train
from .artifacts import read, sha256

__all__ = ["check", "prepare", "replay", "run", "train", "verify"]


def _publish_usdz(artifact, output):
    """Expose a stable, portable filename only after AlpaSim accepts the trained scene."""
    if artifact.get("status") != "verified":
        raise ValueError("Refusing to publish an unverified USDZ")
    source = Path(artifact["usdz"])
    target = output / "scene.usdz"
    try:
        # Keep a single copy of large scenes on filesystems supporting hard links.
        os.link(source, target)
    except OSError as error:
        if error.errno not in {errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.ENOSYS}:
            raise
        partial = output / "scene.usdz.partial"
        shutil.copyfile(source, partial)
        if sha256(partial) != artifact["sha256"]:
            raise ValueError("USDZ copy differs from the verified training artifact")
        partial.rename(target)
    return target


def run(
    config,
    profile,
    output,
    environment,
    *,
    cpu_only=False,
    driving=None,
    driver_env=None,
    **options,
):
    until = options.pop("until", None) or "inputs"
    usdz_only = until == "usdz"
    if usdz_only:
        if cpu_only or driving:
            raise ValueError("USDZ export requires training without a driving model")
        until = "inputs"
    if (driving or not cpu_only) and until != "inputs":
        raise ValueError("Full training requires inputs. Use prepare for earlier stages.")
    if driving:
        print(f"[CHECK] Checking the {driving['model']} driver, weights and cameras", flush=True)
        cameras = profile["cameras"] or [camera.name for camera in config.cameras]
        check_driver_environment(driver_env, driving["model"], output / "driver-check", cameras)
    print(f"[PREPARE] Reading the recording. Target stage: {until}", flush=True)
    inputs = prepare(
        config, profile, output, environment, until=until, cpu_only=cpu_only, **options
    )
    if driving:
        # Check the measured recording length before a potentially expensive GPU fit.
        report = read(ncore_path(inputs).parent / "verification.json")
        counts = {k: v["decoded_and_matched_jpegs"] for k, v in report["cameras"].items()}
        # NCore records inclusive pose timestamps. Match NuRec's exposure export
        # and AlpaSim's exclusive trajectory stop before committing to a GPU fit.
        first, last = report["timestamp_us"]
        first_ends = {}
        for name, camera in report["cameras"].items():
            stamp = camera["timestamp_us"][0]
            first_ends[name] = exposure_interval(stamp, stamp, first, last)[1]
        step_count(counts, (first, last + 1), driving["steps"], first_frame_end_us=first_ends)
    if cpu_only:
        if until == "inputs":
            print("[CHECK] Validating training inputs and the NuRec recipe", flush=True)
            check(profile, inputs, output / "configuration", environment, official=True)
        return {
            "last_stage": until,
            "training_started": False,
            "inputs": str(output / "inputs.json"),
        }
    print(
        f"[TRAIN] Running NuRec {profile.get('recipe', 'car2sim_lidarfree')} followed by USDZ verification",
        flush=True,
    )
    artifact = train(profile, inputs, output / "training", environment)
    if usdz_only:
        scene = _publish_usdz(artifact, output)
        return {
            "last_stage": "usdz",
            "usdz": str(scene),
            "artifact": artifact["usdz"],
            "artifact_json": str(output / "training/artifact.json"),
        }
    print(f"[SCENE] {artifact['usdz']}", flush=True)
    if driving:
        print(
            f"[CLOSED-LOOP] Running {driving['model']} with {output / 'training/artifact.json'}",
            flush=True,
        )
        video = drive(
            artifact["usdz"], output / "closed-loop", driver_env, driving, artifact=artifact
        )
        return {
            "last_stage": "closed-loop",
            "model": driving["model"],
            "artifact": artifact["usdz"],
            "manifest": inputs["manifest"],
            "video": str(video),
        }
    print("[REPLAY] Rendering along the recorded trajectory", flush=True)
    rendered = replay(artifact["usdz"], output / "replay", environment)
    return {
        "last_stage": "replay",
        "artifact": artifact["usdz"],
        "manifest": inputs["manifest"],
        "replay": str(rendered),
        "video": str(output / "replay" / "front.mp4"),
    }
