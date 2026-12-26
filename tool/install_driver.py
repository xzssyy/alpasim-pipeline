"""Install Alpamayo 2 Edge beside the project, or check a user-provided SDK on CPU."""

import argparse
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from alpasim_pipeline.config.environment import CONFIG_PATH, load_environment, report_install

SDK = "https://github.com/NVlabs/alpamayo2-edge.git"
COMMIT = "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
MODEL = "nvidia/Alpamayo2-Edge"
REVISION = "f8951d095de3589b3face1dec3f4394c8ecedb38"


def checkout(target):
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".edge-src-") as tmp:
        repo = Path(tmp) / "sdk"
        subprocess.run(["git", "init", "--quiet", repo], check=True)
        subprocess.run(["git", "-C", repo, "fetch", "--depth=1", SDK, COMMIT], check=True)
        subprocess.run(["git", "-C", repo, "checkout", "--detach", COMMIT], check=True)
        repo.rename(target)


def build(root, venv):
    # Override the caller's UV_PROJECT_ENVIRONMENT. The CLI must keep its CPU dependencies.
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(venv))
    env.pop("VIRTUAL_ENV", None)
    subprocess.run(["uv", "venv", "--python", "3.12", "--relocatable", venv], env=env, check=True)
    subprocess.run(
        ["uv", "sync", "--locked", "--no-dev", "--no-install-project"],
        env=env,
        cwd=root,
        check=True,
    )


def download(python, weights):
    subprocess.run(
        [
            python,
            "-c",
            """
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
                  allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"])
""",
            MODEL,
            REVISION,
            weights,
        ],
        check=True,
    )


def probe(root, python, weights):
    subprocess.run(
        [
            python,
            "-B",
            "-c",
            """
import json, sys
from pathlib import Path
from safetensors import safe_open
from alpamayo2_edge import chat_template, sample
from alpamayo2_edge.checkpoint import validate_checkpoint
path = Path(sys.argv[1])
validate_checkpoint(path)
index = json.loads((path / "model.safetensors.index.json").read_bytes())["weight_map"]
if not index or json.loads((path / "config.json").read_bytes())["model_type"] != "alpamayo2_edge":
    raise ValueError("Expected Alpamayo2-Edge weights")
for shard in set(index.values()):
    with safe_open(path / shard, framework="pt", device="cpu") as f:
        if not {key for key, file in index.items() if file == shard} <= set(f.keys()):
            raise ValueError(f"Incomplete shard: {shard}")
""",
            weights,
        ],
        env=dict(
            os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root / "src"), HF_HUB_OFFLINE="1"
        ),
        check=True,
    )


def install(deps):
    base = deps.expanduser().resolve()
    paths = load_environment(
        CONFIG_PATH, deps=base, fields={"edge_root", "edge_python", "edge_weights"}
    )
    root, python, weights = (Path(paths["edge_" + key]) for key in ("root", "python", "weights"))
    venv = base / "envs/alpamayo2-edge"
    # Only create absent default paths. Never run uv sync in an existing environment.
    create_sdk = root == base / "alpamayo2-edge" and not (root.exists() or root.is_symlink())
    create_env = python == venv / "bin/python" and not (venv.exists() or venv.is_symlink())
    fetch = weights == base / "models/Alpamayo2-Edge" and not (
        weights.exists() or weights.is_symlink()
    )
    if not create_env and not python.is_file():
        raise ValueError(f"Check LINGXI_EDGE_PYTHON: {python}")
    if not fetch and not weights.is_dir():
        raise ValueError(f"Check LINGXI_EDGE_WEIGHTS: {weights}")
    if create_sdk:
        base.mkdir(parents=True, exist_ok=True)
        checkout(root)
    if not (root / "src/alpamayo2_edge/checkpoint.py").is_file():
        raise ValueError(f"Check LINGXI_EDGE_ROOT: {root}")
    with ExitStack() as stack:

        def stage(target):
            target.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(
                tempfile.TemporaryDirectory(dir=target.parent, prefix=".edge-")
            )
            return Path(folder) / target.name

        staged_env = stage(venv) if create_env else None
        if create_env:
            build(root, staged_env)
        exe = staged_env / "bin/python" if create_env else python
        staged_weights = stage(weights) if fetch else weights
        if fetch:
            download(exe, staged_weights)
        probe(root, exe, staged_weights)
        if fetch:
            staged_weights.rename(weights)
        if create_env:
            staged_env.rename(venv)
    print("[PASS] Edge SDK, model configuration, tokenizer files and weight index")
    report_install(base, edge_root=root, edge_weights=weights, edge_python=python)


def main():
    parser = argparse.ArgumentParser(
        description="Install the Alpamayo 2 Edge SDK and model or verify an existing installation"
    )
    parser.add_argument(
        "--model",
        choices=("edge",),
        default="edge",
        help="Automatic installation supports Edge only",
    )
    parser.add_argument("--deps", required=True, help="Dependency directory shared with AlpaSim")
    args = parser.parse_args()
    if not args.deps.strip():
        parser.error("Set DEPS or pass a nonempty directory to --deps")
    try:
        install(Path(args.deps))
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Edge installation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
