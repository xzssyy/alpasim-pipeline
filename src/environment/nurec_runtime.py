"""Launch a standalone NuRec process from the extracted 26.10 runfiles."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

STATIC_3DGUT = "configs/experimental/3dgut/3dgut_colmap.yaml"
VISUAL = "configs/apps/prod/Hyperion-8.1/car2sim_lidarfree.yaml"

# Source the site's trusted bootstrap script in a child, isolating its exports,
# working directory and native loader from the caller. All values are positional.
_LAUNCH = r"""
set -eo pipefail
if [[ -n "$1" ]]; then source "$1"; fi
export NR="$2" WORK="$3" CUDA_VISIBLE_DEVICES="$4" NPY="$5"
export RUNFILES_DIR="$NR/app/run.runfiles"
export M="$RUNFILES_DIR/_main"
export HOME="$WORK/home" TMPDIR="$WORK/tmp"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NUREC_ENABLE_COLORED_EXCEPTIONS=0
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=3
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled HF_HOME="$6/hf-nurec"
export WARP_CACHE_PATH="$6/warp" TORCHINDUCTOR_CACHE_DIR="$6/nurec/inductor"
export LD_LIBRARY_PATH="$NR/usr/local/cuda/compat:$NR/lib-extra${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$7:$M:$RUNFILES_DIR/gsplat+/site_packages:$RUNFILES_DIR/+http_archive+harmonizer/src:$RUNFILES_DIR/+http_archive+cosmos_predict1:$RUNFILES_DIR/rules_python+"
export PATH="$M/_run.venv/bin:$PATH"
shift 7
cd "$M"
native="$NR/native/usr/lib/x86_64-linux-gnu"
# The bundled Python supports safe-path mode. Keep worker filenames such as
# ncore.py and nurec.py from shadowing vendor package imports.
exec "$native/ld-linux-x86-64.so.2" --library-path "$native:$LD_LIBRARY_PATH" "$NPY" -B -P "$@"
"""


def run_nurec(
    script: Path,
    args: list[str],
    environment: dict,
    output: Path,
    *,
    gpu: bool = False,
    interactive: bool = False,
) -> subprocess.CompletedProcess:
    """Keep separate logs for all stages, including rejected configurations."""
    if not environment or not environment.get("nurec_root"):
        raise ValueError("The environment must specify nurec_root")
    root = Path(environment["nurec_root"]).expanduser().resolve(strict=True)
    script = Path(script).resolve(strict=True)
    output = Path(output).expanduser().resolve()
    native = root / "native/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    # Preserve the interpreter symlink so Python discovers its virtual environment.
    python = Path(
        environment.get("nurec_python") or root / "app/run.runfiles/_main/_run.venv/bin/python3"
    ).absolute()
    env_file = environment.get("env_script")
    source = str(Path(env_file).expanduser().resolve(strict=True)) if env_file else ""
    cache = Path(environment.get("cache") or output / "cache").expanduser().resolve()
    for path in (script, native, python):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (output / "logs", output / "tmp", output / "home", cache):
        path.mkdir(parents=True, exist_ok=True)
    device = str(environment.get("gpu", 0)) if gpu else ""
    if gpu and not device.isdigit():
        raise ValueError("Set gpu to one device index")
    command = [
        "bash",
        "-c",
        _LAUNCH,
        "lingxi-nurec",
        source,
        str(root),
        str(output),
        device,
        str(python),
        str(cache),
        str(Path(__file__).resolve().parents[2]),
        str(script),
        *map(str, args),
    ]
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
    if interactive:
        # The viewer owns the terminal until the user stops it.
        proc = subprocess.run(command, env=child_env, check=False)
        if proc.returncode:
            raise RuntimeError(f"NuRec viewer exited with code {proc.returncode}")
        return proc
    with tempfile.NamedTemporaryFile(
        mode="w+b", dir=output / "logs", prefix=f"{script.stem}-", suffix=".log", delete=False
    ) as log:
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            env=child_env,
        )
        log.seek(max(0, log.tell() - 4096))
        result.stdout = log.read().decode("utf-8", "replace")
        if result.returncode:
            raise RuntimeError(
                f"NuRec {script.name} failed ({result.returncode}). See {log.name}\n{result.stdout}"
            )
        return result
