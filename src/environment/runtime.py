"""Launch isolated workers and keep native dependency environments out of the CLI."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

from ..pipeline.artifacts import write

WORKER = Path(__file__).with_name("worker.py").absolute()
ROOT = WORKER.parents[2]
_BOOTSTRAP = """
set -eo pipefail
if [[ -n "$1" ]]; then source "$1"; fi
export PYTHONPATH="$2" CUDA_VISIBLE_DEVICES="$3" HOME="$4" TMPDIR="$4/tmp"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$4/cache" MPLCONFIGDIR="$4/cache/mpl"
shift 4
exec "$@"
"""


def alpasim_paths(environment):
    """Share source validation and import order between the reader and the CPU probe."""
    if not environment.get("alpasim_root"):
        raise ValueError("Set alpasim_root to the external AlpaSim source directory")
    src = Path(environment["alpasim_root"]).resolve() / "src"
    for module in (
        "runtime/alpasim_runtime/data_source_loader.py",
        "utils/alpasim_utils/artifact.py",
    ):
        if not (src / module).is_file():
            raise ValueError(f"Check alpasim_root. Missing module: {src / module}")
    return [src / name for name in ("controller", "runtime", "physics", "eval", "utils")]


def launch(task, request, environment, scratch):
    scratch = Path(scratch).absolute()
    scratch.mkdir(parents=True, exist_ok=True)
    job = scratch / f"{task}-{uuid4().hex}.json"
    write(job, request)
    gpu = task == "render" or (task == "segment" and request.get("device") == "cuda")
    if task not in {"reader", "segment", "closed-loop", "driver-check"}:
        from .nurec_runtime import run_nurec

        run_nurec(WORKER, [task, str(job)], environment, scratch, gpu=gpu)
        return
    prefix = "segmentation" if task == "segment" else "alpasim"
    exe = environment.get(prefix + "_python")
    if not exe or not Path(exe).is_file():
        raise ValueError(f"Set {prefix}_python in the environment profile")
    paths = [ROOT]
    if prefix == "alpasim":
        paths.extend(alpasim_paths(environment))
    (scratch / "tmp").mkdir(exist_ok=True)
    cmd = [
        "bash",
        "-c",
        _BOOTSTRAP,
        "lingxi",
        environment.get("env_script", ""),
        os.pathsep.join(map(str, paths)),
        str(environment.get("gpu", 0)) if gpu else "",
        str(scratch),
        str(exe),
        "-B",
        str(WORKER),
        task,
        str(job),
    ]
    log = job.with_suffix(".log")
    with log.open("wb") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            proc.wait()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(
            f"{task} failed. See {log}\n" + log.read_bytes()[-1600:].decode(errors="replace")
        )
