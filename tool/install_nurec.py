"""Install the pinned NuRec runtime from NVIDIA's image without a Docker daemon."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alpasim_pipeline.config.environment import report_install

VERSION = "26.10.00"
IMAGE = f"nvcr.io/nvidia/nre/nurec-ga:{VERSION}"
# Layer indices below are specific to this ordered list of OCI digests (one per line).
LAYER_ORDER = "263067f805c2f8e062b71eea443bdce47d476ba0000d424e2c4ef7c36ab16f73"
MAIN = Path("app/run.runfiles/_main")
VERSION_FILE = MAIN / "nurec/config/version.py"
LOCAL_VERSION = 'Path(__file__).resolve().parents[5] / "version_file.yaml"'


def download(image):
    print(f"Downloading {IMAGE} with Skopeo (about 8.55 GB)...", flush=True)
    try:
        subprocess.run(
            [
                "skopeo",
                "--override-os",
                "linux",
                "--override-arch",
                "amd64",
                "copy",
                "--preserve-digests",
                f"docker://{IMAGE}",
                f"dir:{image}",
            ],
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install Skopeo or select a cached image with --image-dir") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Image download failed. If authentication is required, run skopeo login nvcr.io and retry."
        ) from exc


def verified_layers(image):
    """Accept Skopeo's dir format and the original numbered offline cache."""
    manifest = json.loads((image / "manifest.json").read_text())
    digests = [layer["digest"] for layer in manifest["layers"]]
    if len(digests) != 33 or any(len(d) != 71 for d in digests):
        raise ValueError("Unexpected image layer count or digest format")
    order = "".join(d + "\n" for d in digests).encode()
    if hashlib.sha256(order).hexdigest() != LAYER_ORDER:
        raise ValueError(f"Image layers differ from the verified NuRec {VERSION} linux/amd64 image")

    print(f"Verifying {len(digests)} image layers...", flush=True)
    paths = []
    checked = set()
    for index, digest in enumerate(digests):
        expected = digest.removeprefix("sha256:")
        blob = image / expected
        if not blob.is_file() and (image / f"{index:02d}.tgz").is_file():
            blob = image / f"{index:02d}.tgz"
        # Identical layers may share a single Skopeo blob.
        if blob not in checked:
            sha = hashlib.sha256()
            with blob.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    sha.update(chunk)
            if sha.hexdigest() != expected:
                raise ValueError(
                    f"SHA-256 mismatch for layer {index}. Check or download {blob} again."
                )
            checked.add(blob)
        paths.append(blob)
    return paths


def unpack(layers, root):
    def extract(index, target, *members):
        subprocess.run(
            [
                "tar",
                "--no-same-owner",
                "--no-same-permissions",
                *(["--no-overwrite-dir"] if sys.platform == "linux" else []),
                "-xzf",
                str(layers[index]),
                "-C",
                str(target),
                *members,
            ],
            check=True,
        )

    # Keep the image's loader and glibc private to the NuRec subprocess.
    (root / "native").mkdir()
    extract(0, root / "native", "usr/lib/x86_64-linux-gnu")
    extract(5, root)  # CUDA compatibility libraries
    for index in range(7, 31):  # Application, Python runfiles and recipes
        extract(index, root)
    extract(32, root)  # version_file.yaml

    version = root / VERSION_FILE
    source = version.read_text()
    old = 'Path("/version_file.yaml")'
    if source.count(old) != 1:
        raise ValueError(f"Unexpected version file path: {version}")
    version.write_text(source.replace(old, LOCAL_VERSION))


def check_layout(root):
    for path in (
        "version_file.yaml",
        "native/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        "usr/local/cuda/compat/libcuda.so.1",
        MAIN / "_run.venv/bin/python3",
        MAIN / "configs/apps/prod/Hyperion-8.1/car2sim_lidarfree.yaml",
        VERSION_FILE,
    ):
        if not (root / path).is_file():
            raise ValueError(f"Incomplete installation. Missing {root / path}")
    if LOCAL_VERSION not in (root / VERSION_FILE).read_text():
        raise ValueError(f"Version file path still needs adjustment in {root / VERSION_FILE}")


def install(deps, image_dir=None):
    base = deps.expanduser().resolve() / "nurec"
    root = base / VERSION
    if root.exists() or root.is_symlink():
        check_layout(root)
        print("Reusing the existing NuRec installation.")
        return root

    base.mkdir(parents=True, exist_ok=True)
    image = image_dir.expanduser().resolve() if image_dir else base / f"image-{VERSION}"
    if image_dir is None and not (image / "manifest.json").is_file():
        download(image)
    layers = verified_layers(image)
    print(f"Extracting NuRec {VERSION} and updating the version file path...", flush=True)
    # Publish only a complete directory. Keep the downloaded layers for retries.
    with tempfile.TemporaryDirectory(prefix=".unpack-", dir=base) as tmp:
        staging = Path(tmp) / VERSION
        staging.mkdir()
        unpack(layers, staging)
        check_layout(staging)
        staging.rename(root)
    return root


def main():
    parser = argparse.ArgumentParser(
        description=f"Download, verify and extract NuRec {VERSION} on Linux x86_64"
    )
    parser.add_argument(
        "--deps", required=True, help="Dependency directory specified by DEPS in the README"
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        help="Skip the download and use cached image layers and manifest.json",
    )
    args = parser.parse_args()
    if not args.deps.strip():
        parser.error("Set DEPS or pass a nonempty directory to --deps")
    try:
        deps = Path(args.deps)
        root = install(deps, args.image_dir)
        report_install(deps, nurec_root=root)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"NuRec installation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
