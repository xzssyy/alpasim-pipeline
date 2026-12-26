"""Check the external AlpaSim sources and both CPU runtimes without running a fit."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTED_COMMIT = "0fceec9ebc917a7f910811b677739ddebbabba51"


def source_version(source):
    """Git metadata is optional when a user supplies an extracted source archive."""
    if (source / ".git").exists():
        try:
            commit = subprocess.run(
                ["git", "-C", str(source), "rev-parse", "HEAD"],
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
        else:
            if commit == TESTED_COMMIT:
                return f"verified revision {commit[:12]}"
            return f"revision {commit[:12]} differs from the tested revision {TESTED_COMMIT[:12]}"
    return "Git revision unavailable. Checking runtime imports."


def check_alpasim(env, temp):
    from .runtime import _BOOTSTRAP, alpasim_paths

    missing = [key for key in ("alpasim_root", "alpasim_python") if not env.get(key)]
    if missing:
        raise ValueError("Missing settings: " + ", ".join(missing))
    source = Path(env["alpasim_root"]).resolve()
    paths = [ROOT, *alpasim_paths(env)]
    print(f"[INFO] AlpaSim {source_version(source)}  {source}", flush=True)
    python = env.get("alpasim_python")
    if not python or not Path(python).is_file():
        raise ValueError(f"Invalid alpasim_python path: {python}")
    code = """
import sys, utils_rs
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path
from alpasim_grpc.v0 import runtime_pb2
from alpasim_utils.artifact import Artifact
from alpasim_runtime.data_source_loader import ArtifactDataSourceProvider
for cls in (Artifact, ArtifactDataSourceProvider):
    path = Path(sys.modules[cls.__module__].__file__).resolve()
    if not path.is_relative_to(Path(sys.argv[1]).resolve()):
        raise RuntimeError(f"Imported AlpaSim from an unexpected location: {path}")
from alpasim_controller import server
from alpasim_runtime.runtime_context import parse_simulator_config
from eval.schema import EvalConfig
if find_spec("alpasim_driver") is None:
    raise RuntimeError("Missing alpasim_driver")
models = {ep.name for ep in entry_points(group="alpasim.models")}
missing = {"alpamayo2_edge", "alpamayo2"} - models
if missing:
    raise RuntimeError(f"Missing AlpaSim Driver entry points: {sorted(missing)}")
print("ALPASIM_OK")
"""
    (temp / "tmp").mkdir(exist_ok=True)
    proc = subprocess.run(
        [
            "bash",
            "-c",
            _BOOTSTRAP,
            "check",
            env.get("env_script", ""),
            os.pathsep.join(map(str, paths)),
            "",
            str(temp),
            python,
            "-B",
            "-c",
            code,
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode or "ALPASIM_OK" not in proc.stdout.splitlines():
        message = proc.stderr.strip() or f"Runtime import failed with {python}"
        raise ValueError(
            f"{message}  Install the closed-loop dependencies in a new --deps directory or select an existing full AlpaSim environment."
        )
    return f"gRPC, Rust extension, USDZ reader, Runtime, Controller, Eval and Driver entry points  {python}"


def check_nurec(env, temp):
    from .nurec_runtime import STATIC_3DGUT, VISUAL, run_nurec

    if not env.get("nurec_root"):
        raise ValueError("Missing nurec_root")
    main = Path(env["nurec_root"]) / "app/run.runfiles/_main"
    for file in (
        "run.py",
        STATIC_3DGUT,
        VISUAL,
        "apps/viewer/usdz_viewer.py",
        "nurec/config/parse.py",
    ):
        if not (main / file).is_file():
            raise ValueError(f"Missing file: {main / file}")
    # Import CPU interfaces only. Importing the viewer itself would require CUDA.
    script = temp / "probe.py"
    script.write_text(
        """from nurec import __version__
from ncore.data.v4 import SequenceLoaderV4, SequenceComponentGroupsWriter
print("NUREC_VERSION", getattr(__version__, "version_string", __version__))
""",
        encoding="utf-8",
    )
    result = run_nurec(script, [], dict(env, cache=str(temp / "cache")), temp, gpu=False)
    version = next(
        (
            line.split()[-1]
            for line in result.stdout.splitlines()
            if line.startswith("NUREC_VERSION ")
        ),
        "",
    )
    if not version.startswith("26.10."):
        raise ValueError(f"Expected NuRec 26.10.x. Detected version: {version or 'unknown'}")
    return f"{version}  NCore V4, static 3DGUT and dynamic Car2Sim recipes, and viewer entry point"


def add_arguments(parser, *, default=None):
    parser.add_argument(
        "--model",
        choices=("edge", "super"),
        help="Also check the closed-loop driver without a USDZ file",
    )
    parser.add_argument(
        "--config",
        "--environment",
        dest="environment",
        type=Path,
        default=default or ROOT / "configs/config.yaml",
        help="Runtime configuration file (default: configs/config.yaml)",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check AlpaSim and NuRec environments on CPU")
    add_arguments(parser)
    args = parser.parse_args(argv)
    return check_environment(args.environment, args.model)


def check_environment(path: Path, model=None) -> int:
    """Report both runtimes independently after validating the site configuration."""
    failures = []

    def check(label, fn, *params):
        print(f"[CHECK] {label}", flush=True)
        try:
            result = fn(*params)
        except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
            failures.append(label)
            message = str(err).strip() or type(err).__name__
            print(f"[FAIL] {label}  {message.splitlines()[-1]}")
            return None
        print(f"[PASS] {label}  {result}")
        return result

    def profile():
        from ..config.environment import load_environment

        if not path.is_file():
            raise ValueError(f"Configuration file {path} not found. Specify a file with --config.")
        env.update(
            load_environment(
                path,
                fields={
                    "alpasim_root",
                    "alpasim_python",
                    "nurec_root",
                    "nurec_python",
                    "env_script",
                },
            )
        )
        if env.get("env_script") and not Path(env["env_script"]).is_file():
            raise ValueError(f"Missing env_script: {env['env_script']}")
        return path

    def driver(temp):
        from ..simulation.closed_loop import check_driver_environment, driver_environment

        return check_driver_environment(driver_environment(path, model), model, temp / "driver")

    env = {}
    configured = check("Local configuration", profile)
    if configured:
        with tempfile.TemporaryDirectory(prefix="lingxi-check-") as scratch:
            check("AlpaSim runtime", check_alpasim, env, Path(scratch))
            check("NuRec runtime", check_nurec, env, Path(scratch))
            if model:
                check("Closed-loop driver", driver, Path(scratch))
    else:
        print("[SKIP] Invalid configuration. Skipping AlpaSim and NuRec runtime checks.")
    if failures:
        print("Failed checks: " + ", ".join(failures))
        return 1
    print("Environment checks passed. GPU inference, training and rendering were not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
