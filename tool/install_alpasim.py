"""Install the pinned AlpaSim closed-loop runtime and USDZ reader."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpasim_pipeline.config.environment import report_install
from alpasim_pipeline.environment.check import TESTED_COMMIT, check_alpasim

REPOSITORY = "https://github.com/NVlabs/alpasim.git"
TAG = "v2026.12"
TRAJDATA = "trajdata-alpasim @ git+https://github.com/NVlabs/trajdata.git@64b4baec4c70361e8ab03d72325ffa62df02a22c"
SERVICES = ("utils", "plugins", "eval", "runtime", "physics", "controller", "trafficsim")
CLOSED_LOOP = (
    TRAJDATA,
    "torch==2.8.0",
    "torchvision==0.23.0",
    "setuptools<82",
    "pandas<3",
    "einops",
    "pygame",
    "click",
    "hydra-core",
    "opencv-python-headless",
)

RPC = (
    "grpcio-tools==1.62.3",
    "protobuf==4.25.9",
    "grpcio==1.86.1",
)


def verify_source(source):
    if not (source / ".git").exists():
        raise ValueError(f"{source} exists but is not an AlpaSim Git repository. Check --deps.")
    head = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if head != TESTED_COMMIT:
        raise ValueError(
            f"Unexpected revision {head[:12]} in {source}. Expected {TESTED_COMMIT[:12]}. "
            "Existing files were preserved. Use a new --deps directory."
        )


def checkout(source):
    if source.exists() or source.is_symlink():
        verify_source(source)
        return

    print(f"Downloading AlpaSim {TAG} source...", flush=True)
    with tempfile.TemporaryDirectory(dir=source.parent, prefix=".checkout-") as tmp:
        clone = Path(tmp) / "alpasim"
        # Sample USDZ files in Git LFS are unnecessary for user-provided scenes.
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", TAG, REPOSITORY, clone],
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
            check=True,
        )
        verify_source(clone)
        clone.rename(source)


def probe(source, venv):
    python = venv / "bin/python"
    if not python.is_file():
        raise ValueError(
            f"Incomplete environment. Missing {python}. Existing files were preserved. Check --deps."
        )
    env = {"alpasim_root": str(source), "alpasim_python": str(python)}
    with tempfile.TemporaryDirectory(dir=venv.parent, prefix=".probe-") as tmp:
        print("[PASS]", check_alpasim(env, Path(tmp)))


def install(deps):
    base = deps.expanduser().resolve()
    source = base / "alpasim"
    venv = base / "envs/alpasim"
    reuse = venv.exists() or venv.is_symlink()
    required = ["git"] if reuse else ["git", "uv", "cargo", "cc"]
    missing = [cmd for cmd in required if not shutil.which(cmd)]
    if missing:
        raise RuntimeError(
            f"Missing commands: {', '.join(missing)}. See --help for installation instructions."
        )

    base.mkdir(parents=True, exist_ok=True)
    checkout(source)
    if reuse:
        print("Checking the existing environment without changing its dependencies.", flush=True)
        probe(source, venv)
    else:
        venv.parent.mkdir(parents=True, exist_ok=True)
        # A failed build should never leave a partial environment at the final path.
        with tempfile.TemporaryDirectory(dir=venv.parent, prefix=".build-") as tmp:
            stage = Path(tmp) / "alpasim"
            subprocess.run(["uv", "venv", "--python", "3.12", "--relocatable", stage], check=True)
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    stage / "bin/python",
                    "--no-sources",
                    source / "src/grpc",
                    source / "src/utils_rs",
                    *RPC,
                    *CLOSED_LOOP,
                    *(source / "src" / mod for mod in SERVICES),
                ],
                check=True,
            )
            # Install entry points only. Each selected SDK owns its own Transformers version.
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    stage / "bin/python",
                    "--no-deps",
                    source / "src/driver",
                ],
                check=True,
            )
            probe(source, stage)
            stage.rename(venv)
    return source, venv / "bin/python"


def main():
    parser = argparse.ArgumentParser(
        description=f"Install AlpaSim {TAG} for closed-loop evaluation on Linux x86_64 with Python 3.12",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""A new installation requires Git, uv, C/C++ build tools and Rust. On Ubuntu, run
  sudo apt-get update
  sudo apt-get install -y git curl build-essential pkg-config
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  source "$HOME/.cargo/env"
NuRec also requires tar and Skopeo. Run sudo apt-get install -y tar skopeo
The installer includes the USDZ reader, Runtime, Controller, Eval and Driver. Supply driving models separately.""",
    )
    parser.add_argument("--deps", required=True, help="Dependency directory shared with NuRec")
    # Accept the flag used by older install commands.
    parser.add_argument("--closed-loop", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.deps.strip():
        parser.error("Set DEPS or pass a nonempty directory to --deps")
    try:
        deps = Path(args.deps)
        source, python = install(deps)
        report_install(deps, alpasim_root=source, alpasim_python=python)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"AlpaSim installation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
