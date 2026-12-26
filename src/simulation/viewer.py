"""Verify a scene with AlpaSim and serve the NuRec USDZ Viewer over loopback."""

import argparse
import socket
import tempfile
from pathlib import Path

HOST = "127.0.0.1"


def serve(usdz: Path, config: Path, port: int, *, full_overlays: bool = False):
    from ..config.environment import load_environment
    from ..environment.nurec_runtime import run_nurec
    from .reader import verify

    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    scene = usdz.expanduser().resolve(strict=True)
    if not scene.is_file() or scene.suffix.lower() != ".usdz" or not scene.stat().st_size:
        raise ValueError("Use --usdz to select a nonempty USDZ file")
    with socket.socket() as probe:
        try:
            probe.bind((HOST, port))
        except OSError as exc:
            raise ValueError(f"{HOST}:{port} is unavailable. Choose another --port. {exc}") from exc
    env = load_environment(
        config,
        fields={
            "alpasim_root",
            "alpasim_python",
            "nurec_root",
            "nurec_python",
            "env_script",
            "cache",
        },
    )
    with tempfile.TemporaryDirectory(prefix="usdz-viewer-") as tmp:
        work = Path(tmp)
        print(f"[AlpaSim] Checking {scene}", flush=True)
        report = verify(scene, work / "verification", env)
        print(
            f"[AlpaSim] {report['scene_id']}  Camera frame counts: {report['frame_counts']}  "
            f"Traffic objects: {report['traffic_objects']}",
            flush=True,
        )
        print(
            f"[NuRec] Loading scene. Open http://{HOST}:{port}/ once Viser starts. Press Ctrl+C to stop.",
            flush=True,
        )
        options = ["--artifact-path", str(scene), "--port", str(port)]
        if full_overlays:
            options.append("--full-overlays")
        run_nurec(
            Path(__file__),
            options,
            env,
            work,
            gpu=True,
            interactive=True,
        )


def _run_viewer(argv):
    # Only this isolated NuRec process imports the GUI and CUDA libraries.
    from apps.viewer.abstract_viewer import RenderStateMachine
    from apps.viewer.usdz_viewer import Artifact, USDZViewer

    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-path", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--full-overlays", action="store_true")
    args = parser.parse_args(argv)
    if not args.full_overlays:
        # NuRec 26.10 transmits both hidden layers before the first image. Leave
        # their optional handles unset without touching GPU rendering or poses.
        RenderStateMachine._add_gaussian_centers_point_cloud = lambda self: None
        RenderStateMachine._update_ego = lambda self: None

    viewer = USDZViewer(Artifact(source=args.artifact_path), host=HOST, port=args.port)
    # Override the USDZ preview defaults in memory before the first client connects.
    # NuRec divides both image dimensions by the active subsampling step.
    step = viewer.config.ray_subsampling_step
    step.high_resolution = 1.0
    step.low_resolution = 2.0
    viewer.start_server()
    return viewer


if __name__ == "__main__":
    import signal
    import sys

    # The parent owns terminal interrupts and reaps this worker. Avoid triggering
    # the inverted server-state check in NuRec 26.10's Ctrl+C handler.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    server = _run_viewer(sys.argv[1:])
    while True:
        signal.pause()
