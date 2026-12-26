"""Install SegFormer-B0 for both recording adapters and verify it on CPU."""

import argparse
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from alpasim_pipeline.config import environment
from alpasim_pipeline.data.inputs import check_report, digest
from alpasim_pipeline.data.segmentation import MODEL, WEIGHTS_SHA256
from alpasim_pipeline.environment.runtime import launch
from alpasim_pipeline.pipeline.artifacts import write

FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")


def create_env(target):
    print("Creating a Python 3.12 segmentation environment with uv...", flush=True)
    subprocess.run(["uv", "venv", "--python", "3.12", "--relocatable", target], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            target / "bin/python",
            "-r",
            ROOT / "requirements-segmentation.txt",
        ],
        check=True,
    )


def download(python, target):
    print(f"Downloading {MODEL}...", flush=True)
    # Run the Hub client in the segmentation environment, never the project interpreter.
    subprocess.run(
        [
            python,
            "-c",
            (
                "import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=sys.argv[3:])"
            ),
            MODEL,
            target,
            *FILES,
        ],
        check=True,
    )


def check_weights(weights):
    for name in FILES:
        if not (weights / name).is_file():
            raise ValueError(f"Missing model file {weights / name}. Check segmentation_weights.")
    if digest(weights / "pytorch_model.bin") != WEIGHTS_SHA256:
        raise ValueError(f"SegFormer-B0 weight SHA-256 mismatch: {weights}")


def probe(python, weights, settings):
    """Exercise the same offline worker as prepare, without needing a recording."""
    print("Checking SegFormer-B0 segmentation on CPU...", flush=True)
    with tempfile.TemporaryDirectory(prefix="segformer-check-") as tmp:
        work = Path(tmp)
        # A small RGB test frame keeps Pillow and PyTorch out of the main environment.
        image = work / "sample.ppm"
        image.write_bytes(b"P6\n32 32\n255\n" + bytes([128, 128, 128]) * 32 * 32)
        row = {
            "frame": 0,
            "camera": "front",
            "name": "front",
            "width": 32,
            "height": 32,
            "timestamp_us": 1,
            "path": image.name,
            "sha256": digest(image),
        }
        manifest = work / "manifest.json"
        write(manifest, {"sequence_id": "probe", "camera_ids": {"front": "front"}, "rows": [row]})
        output = work / "result"
        launch(
            "segment",
            {
                "manifest": str(manifest),
                "output": str(output),
                "weights": str(weights),
                "batch_size": 1,
                "device": "cpu",
            },
            dict(settings, segmentation_python=str(python)),
            work / "runtime",
        )
        report = check_report(
            output / "inference.json", {"model": MODEL, "images": 1, "device": "cpu"}
        )
        if len(report["classes"]) != 19 or report["classes"][0] != "road":
            raise ValueError("Segmentation output does not match the 19 Cityscapes classes")


def install(deps):
    base = deps.expanduser().resolve()
    site = environment.CONFIG_PATH
    settings = environment.load_environment(
        site, deps=base, fields={"segmentation_python", "segmentation_weights", "env_script"}
    )
    venv = base / "segmentation"
    python = Path(settings.get("segmentation_python", venv / "bin/python"))
    weights = Path(settings.get("segmentation_weights", base / "models/segformer-b0"))
    # A user-configured path is never an installation destination.
    new_env = python == venv / "bin/python" and not (venv.exists() or venv.is_symlink())
    new_weights = weights == base / "models/segformer-b0" and not (
        weights.exists() or weights.is_symlink()
    )
    if not new_env and not python.is_file():
        raise ValueError(f"Invalid segmentation interpreter {python}. Check segmentation_python.")
    if not new_weights:
        check_weights(weights)

    with ExitStack() as stack:
        exe, model_dir = python, weights
        if new_env:
            base.mkdir(parents=True, exist_ok=True)
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=base))
            stage = Path(temp) / "segmentation"
            create_env(stage)
            exe = stage / "bin/python"
        if new_weights:
            weights.parent.mkdir(parents=True, exist_ok=True)
            temp = stack.enter_context(tempfile.TemporaryDirectory(dir=weights.parent))
            model_dir = Path(temp) / "segformer-b0"
            download(exe, model_dir)
            check_weights(model_dir)
        probe(exe, model_dir, settings)
        if new_env:
            stage.rename(venv)
        if new_weights:
            model_dir.rename(weights)
    return python, weights


def main():
    parser = argparse.ArgumentParser(
        description="Install or reuse SegFormer-B0 and verify the configured paths"
    )
    parser.add_argument(
        "--deps", required=True, help="Dependency directory shared with AlpaSim and NuRec"
    )
    args = parser.parse_args()
    if not args.deps.strip():
        parser.error("Set DEPS or pass a nonempty directory to --deps")
    deps = Path(args.deps)
    try:
        python, weights = install(deps)
        environment.report_install(deps, segmentation_python=python, segmentation_weights=weights)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"SegFormer installation failed: {error}", file=sys.stderr)
        return 1
    print("[PASS] SegFormer-B0 weight verification and CPU segmentation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
