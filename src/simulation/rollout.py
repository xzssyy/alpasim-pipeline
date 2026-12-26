"""AlpaSim-side rollout worker. Services listen on loopback for one isolated scene."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import yaml

from ..pipeline.artifacts import write


def allocate_ports():
    with ExitStack() as stack:
        ports = {}
        for name in ("renderer", "driver", "controller"):
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            ports[name] = sock.getsockname()[1]
        return ports


def configure(job, ports):
    out = Path(job["output"])
    scenes = out / "scenes"
    scenes.mkdir()
    (scenes / (job["uuid"] + ".usdz")).symlink_to(job["usdz"])
    tick = job["tick_us"]
    cameras = [
        {
            "logical_id": name,
            "width": 960,
            "height": 540 if name == "camera_front" else 768,
            "frame_interval_us": tick,
            "shutter_duration_us": 1,
        }
        for name in job["camera_ids"]
    ]
    endpoints = {name: {"n_concurrent_rollouts": 1} for name in ports}
    endpoints.update(
        physics={"skip": True, "n_concurrent_rollouts": 1},
        trafficsim={"skip": True, "n_concurrent_rollouts": 1},
        frame_quality={"skip": True, "n_concurrent_rollouts": 0},
        do_shutdown=False,
        startup_timeout_s=480,
        sensorsim_cache_size=2,
    )
    runtime = {
        "max_rollout_retries": 0,
        "eval_processes": 1,
        "nr_workers": 1,
        "smooth_trajectories": False,
        "enable_autoresume": False,
        "renderer": {"kind": "sensorsim"},
        "data_source_provider": {
            "kind": "usdz",
            "usdz": {"artifact_cache_size": 1, "data_dir": str(scenes)},
        },
        "scenes": [
            {
                "source": {"clip_id": job["clip"], "usdz_uuid": job["uuid"]},
                "policy_start_us": "AUTO",
            }
        ],
        "prometheus": {"worker_ports": [0], "url": None},
        "endpoints": endpoints,
        "simulation_config": {
            "n_sim_steps": job["steps"],
            "n_rollouts": 1,
            "control_timestep_us": tick,
            "force_gt_duration_us": job["warmup"] * tick,
            "skip_driver_during_force_gt": True,
            "force_gt_frame_cache": {"enabled": False, "cache_dir": str(out / "force_gt")},
            "send_recording_ground_truth": False,
            "send_vectorized_observation": False,
            "write_asl": True,
            "render_bundling": "BATCH_RENDER_RGB",
            "pose_reporting_interval_us": 0,
            "planner_delay_us": 0,
            "assert_zero_decision_delay": True,
            "min_traffic_duration_us": 3000000,
            "physics_update_mode": "NONE",
            "route_generator_type": "NONE",
            "route_start_offset_m": 0.0,
            "nav_instruction": {"source": "none"},
            "cameras": cameras,
            "vehicle": {
                "aabb_x_m": 3.7,
                "aabb_y_m": 1.4,
                "aabb_z_m": 2.0,
                "aabb_x_offset_m": -1.85,
                "aabb_y_offset_m": 0.0,
                "aabb_z_offset_m": 0.0,
            },
        },
    }
    net = {
        name: {
            "endpoints": [{"address": f"127.0.0.1:{ports[name]}", "managed": False}]
            if name in ports
            else []
        }
        for name in (*ports, "physics", "trafficsim", "frame_quality")
    }
    controller = {
        "mpc_implementation": "nonlinear",
        "n_horizon": 20,
        "dt_mpc": 0.1,
        "gains": {
            "long_position_weight": 2.0,
            "lat_position_weight": 1.0,
            "heading_weight": 1.0,
            "acceleration_weight": 0.1,
            "rel_front_steering_angle_weight": 5.0,
            "rel_acceleration_weight": 1.0,
            "idx_start_penalty": 10,
        },
    }
    for name, config in {
        "user": runtime,
        "network": net,
        "eval": {"enabled": False, "num_processes": 1},
        "controller": controller,
        "run_metadata": {"run_name": out.name},
        "driver_config": driver_config(job, ports["driver"]),
    }.items():
        (out / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def driver_config(job, port):
    out = Path(job["output"])
    model = job["model"]
    return {
        "host": "127.0.0.1",
        "port": port,
        "output_dir": str(out / "driver"),
        "log_level": "INFO",
        "plot_debug_images": False,
        "route": {"use_waypoint_commands": False},
        "trajectory_optimizer": {"enabled": False},
        "inference": {
            "context_length": 21 if model == "edge" else 4,
            "max_batch_size": 1,
            "subsample_factor": 1,
            "use_cameras": list(job["camera_ids"]),
        },
        "model": {
            "model_type": "alpamayo2_edge" if model == "edge" else "alpamayo2",
            "checkpoint_path": job["environment"][model + "_weights"],
            "device": "cuda",
            "diffusion_expert_cuda_graph": False,
            "diffusion_expert_cuda_graph_max_graphs": 1,
            "force_determinism": True,
            "image_decode_device": "cpu",
            "num_trajectory_samples": 1,
            "trajectory_candidate_microbatch_size": None,
            "trajectory_selection": {
                "max_num_distance_points": 64,
                "skip_first_n_distance_points": 0,
                "strategy": "ALWAYS_FIRST",
            },
        },
    }


def probe_driver(job):
    # Hydra resolves the same driver config as a rollout without opening any ports or loading a scene.
    from alpasim_controller import server
    from alpasim_runtime.runtime_context import parse_simulator_config
    from eval.schema import EvalConfig

    out = Path(job["output"])
    (out / "driver_config.yaml").write_text(yaml.safe_dump(driver_config(job, 0), sort_keys=False))
    cmds = commands(job, {"driver": 0, "controller": 0, "renderer": 0})
    check_driver(cmds["driver"], out)
    write(
        out / "driver-check.json",
        {
            "verified": True,
            "model": job["model"],
            "controller": server.__name__,
            "runtime": parse_simulator_config.__module__,
            "eval": EvalConfig.__module__,
        },
    )


def commands(job, ports):
    env = job["environment"]
    out = Path(job["output"])
    model = job["model"]
    nr = Path(env["nurec_root"])
    root = Path(env["alpasim_root"])
    cache = Path(env.get("cache", out / "cache"))
    weights = Path(env[model + "_weights"])
    sdk = Path(env[model + "_root"]) / "src"
    lib = Path(sys.prefix) / "lib/python3.12/site-packages"
    for path in (
        nr / "app/run",
        root / "data/nre-artifacts/ego-hoods",
        sdk,
        lib,
        weights / "config.json",
        weights / "model.safetensors.index.json",
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    if not os.access(nr / "app/run", os.X_OK):
        raise ValueError(f"NuRec renderer is not executable: {nr}/app/run")
    shards = json.loads((weights / "model.safetensors.index.json").read_bytes())["weight_map"]
    if not shards or any(not (weights / name).is_file() for name in set(shards.values())):
        raise ValueError(f"Incomplete model weights: {weights}")
    base = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        HF_HOME=str(cache / "hf-nurec"),
        WARP_CACHE_PATH=str(cache / "warp"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )
    driver = dict(
        base,
        SIMULATION_LIB=str(lib),
        ROLLOUT_REQUEST=str(out / "request.json"),
        PYTHONPATH=str(sdk),
        CUDA_VISIBLE_DEVICES=str(job["driver_gpu"]),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    renderer = dict(
        base,
        CUDA_VISIBLE_DEVICES=str(env["gpu"]),
        MAX_JOBS="3",
        LD_LIBRARY_PATH=f"{nr}/usr/local/cuda/compat:{nr}/lib-extra:{base.get('LD_LIBRARY_PATH', '')}",
    )
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "RUNFILES_DIR"):
        renderer.pop(key, None)
    return {
        "driver": (
            [
                env[model + "_python"],
                "-B",
                str(Path(__file__).with_name("alpamayo.py")),
                "--config-path",
                str(out),
                "--config-name",
                "driver_config",
            ],
            driver,
            out,
        ),
        "renderer": (
            [
                str(nr / "app/run"),
                "serve-grpc",
                "--host=127.0.0.1",
                f"--port={ports['renderer']}",
                f"--egocar-hood-dir={root}/data/nre-artifacts/ego-hoods",
                "--download-cache-dir",
                str(cache / "assets"),
                "--cache-size=2",
                "--max-workers=2",
                "--enable-editing-actors",
            ],
            renderer,
            nr,
        ),
        "controller": (
            [
                sys.executable,
                "-m",
                "alpasim_controller.server",
                "--host=127.0.0.1",
                f"--port={ports['controller']}",
                f"--log_dir={out}",
                f"--config={out}/controller.yaml",
            ],
            base,
            out,
        ),
        "runtime": (
            [
                sys.executable,
                "-m",
                "alpasim_runtime.simulate",
                f"--user-config={out}/user.yaml",
                f"--network-config={out}/network.yaml",
                f"--eval-config={out}/eval.yaml",
                f"--log-dir={out}",
            ],
            base,
            out,
        ),
    }


def preflight(job, cmds):
    from alpasim_controller import server
    from alpasim_runtime.runtime_context import parse_simulator_config
    from alpasim_utils.yaml_utils import typed_parse_config
    from eval.schema import EvalConfig

    out = Path(job["output"])
    parse_simulator_config(str(out / "user.yaml"), str(out / "network.yaml"))
    typed_parse_config(str(out / "eval.yaml"), EvalConfig)
    # The live run starts the driver once. Only a CPU preflight needs Hydra's dry run.
    if job["check_only"]:
        check_driver(cmds["driver"], out)
    write(
        out / "preflight.json",
        {
            "verified": True,
            "controller": server.__name__,
            "model": job["model"],
            "clip": job["clip"],
            "cameras": job["camera_ids"],
            "steps": job["steps"],
            "driver_config_checked": job["check_only"],
            "inference": False,
        },
    )


def check_driver(driver, out):
    cmd, env, cwd = driver
    with (out / "driver-check.log").open("wb") as log:
        proc = subprocess.run(
            [*cmd, "--cfg", "job"],
            cwd=cwd,
            env=dict(env, CUDA_VISIBLE_DEVICES=""),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=900,
            check=False,
        )
    if proc.returncode:
        log = out / "driver-check.log"
        raise RuntimeError(
            f"Driver import/config failed: {log}\n"
            + log.read_bytes()[-1200:].decode(errors="replace")
        )


def execute_rollout(job):
    ports = allocate_ports()
    configure(job, ports)
    cmds = commands(job, ports)
    preflight(job, cmds)
    if job["check_only"]:
        return
    cache = Path(job["environment"].get("cache", Path(job["output"]) / "cache"))
    (cache / "assets").mkdir(parents=True, exist_ok=True)
    run_services(job, cmds, ports)


def validate_timeline(job, cameras, requests, plans, controls):
    """Reject truncated logs, missing control steps and replay-only sessions."""
    expected = job["steps"] + 1
    if set(cameras) != set(job["camera_ids"]):
        raise ValueError("ASL camera set differs from the driver inputs")
    times = sorted(cameras["camera_front"])
    if len(times) != expected or any(b - a != job["tick_us"] for a, b in zip(times, times[1:])):
        raise ValueError("Missing or irregular front-camera frames")
    if any(sorted(stamps) != times for stamps in cameras.values()):
        raise ValueError("Camera streams are not synchronized")
    if (
        controls != job["steps"]
        or not requests
        or requests != times[job["warmup"] : -1]
        or requests != [p["timestamp_us"] for p in plans]
    ):
        raise ValueError("Incomplete closed-loop feedback after recorded history")


async def extract(job, asl, *, check_navigation=True):
    from collections import defaultdict

    from alpasim_utils.logs import async_read_pb_log

    out = Path(job["output"])
    front = out / "front"
    front.mkdir()
    cameras = defaultdict(list)
    requests, plans, controls = [], [], []
    async for message in async_read_pb_log(str(asl), raise_on_malformed=True):
        kind = message.WhichOneof("log_entry")
        if kind == "driver_camera_image":
            image = message.driver_camera_image.camera_image
            stamp = int(image.frame_end_us)
            if not image.image_bytes:
                raise ValueError("Empty camera image")
            cameras[image.logical_id].append(stamp)
            if image.logical_id == "camera_front":
                (front / f"{stamp}.jpg").write_bytes(image.image_bytes)
        elif kind == "driver_request":
            requests.append(int(message.driver_request.time_now_us))
        elif kind == "driver_return":
            trajectory = message.driver_return.trajectory.poses
            if not trajectory:
                raise ValueError("Empty driver plan")
            plans.append(
                {
                    "timestamp_us": int(trajectory[0].timestamp_us),
                    "xy_m": [[p.pose.vec.x, p.pose.vec.y] for p in trajectory],
                }
            )
        elif kind == "controller_return":
            states = message.controller_return.states
            if not states:
                raise ValueError("Empty MPC response")
            last = states[-1]
            controls.append(
                {
                    "timestamp_us": int(last.timestamp_us),
                    "xy_m": [last.pose_local_to_rig.vec.x, last.pose_local_to_rig.vec.y],
                }
            )
    validate_timeline(job, cameras, requests, plans, len(controls))
    if check_navigation:
        nav = [json.loads(row) for row in (out / "navigation.jsonl").read_text().splitlines()]
        if [n["timestamp_us"] for n in nav] != requests or any(n["points"] <= 0 for n in nav):
            raise ValueError("Driver inference timestamps do not match ASL")
    frames = [
        {"camera": "camera_front", "frame": i, "start_us": stamp, "path": f"front/{stamp}.jpg"}
        for i, stamp in enumerate(sorted(cameras["camera_front"]))
    ]
    return write(
        out / "rollout.json",
        {
            "verified": True,
            "asl": str(asl),
            "frames": frames,
            "model": job["model"],
            "plans": plans,
            "controller": controls,
            "navigation_checked": check_navigation,
        },
    )


def wait_ready(jobs, ports):
    import grpc
    from alpasim_grpc.v0 import (
        common_pb2,
        controller_pb2_grpc,
        egodriver_pb2_grpc,
        sensorsim_pb2_grpc,
    )

    stubs = {
        "renderer": sensorsim_pb2_grpc.SensorsimServiceStub,
        "controller": controller_pb2_grpc.VDCServiceStub,
        "driver": egodriver_pb2_grpc.EgodriverServiceStub,
    }
    deadline = time.monotonic() + 1800
    for name, stub in stubs.items():
        with grpc.insecure_channel(f"127.0.0.1:{ports[name]}") as channel:
            while time.monotonic() < deadline:
                check_services(jobs)
                try:
                    stub(channel).get_version(common_pb2.Empty(), timeout=3, wait_for_ready=True)
                    break
                except grpc.RpcError as error:
                    if error.code() not in (
                        grpc.StatusCode.DEADLINE_EXCEEDED,
                        grpc.StatusCode.UNAVAILABLE,
                    ):
                        raise
            else:
                raise TimeoutError(f"{name} startup timed out")


def check_services(jobs):
    for name, process in jobs.items():
        if name != "runtime" and process.poll() is not None:
            raise RuntimeError(f"{name} exited, check {name}.log")


def stop_services(jobs):
    for process in reversed(list(jobs.values())):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    for process in jobs.values():
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def run_services(job, cmds, ports):
    out = Path(job["output"])
    jobs = {}

    def start(name):
        cmd, env, cwd = cmds[name]
        with (out / f"{name}.log").open("wb") as log:
            jobs[name] = subprocess.Popen(
                cmd, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )

    def shutdown(*_):
        raise SystemExit(143)

    previous = signal.signal(signal.SIGTERM, shutdown)
    try:
        for name in ports:
            start(name)
        wait_ready(jobs, ports)
        start("runtime")
        deadline = time.monotonic() + max(1800, job["steps"] * 30)
        while jobs["runtime"].poll() is None:
            check_services(jobs)
            if time.monotonic() > deadline:
                raise TimeoutError("AlpaSim runtime timeout")
            time.sleep(1)
        if jobs["runtime"].returncode:
            raise RuntimeError(f"Rollout failed. See {out}/runtime.log")
    finally:
        stop_services(jobs)
        signal.signal(signal.SIGTERM, previous)
    logs = list(out.rglob("rollout.asl"))
    if len(logs) != 1:
        raise ValueError(f"Expected one ASL log, got {len(logs)}")
    asyncio.run(extract(job, logs[0]))
