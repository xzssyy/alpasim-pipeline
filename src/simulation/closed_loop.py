"""Plan an Alpamayo rollout from verified USDZ metadata in the lightweight CLI."""

from pathlib import Path
from uuid import UUID

from ..config.environment import load_environment
from ..environment.runtime import launch
from ..pipeline.artifacts import fresh, read, run_record, write
from .reader import verify
from .video import make_video

TICK_US = 100_000
WARMUP = 22
CAMERAS = {
    "camera_front": 1,
    "camera_front_left": 0,
    "camera_front_right": 2,
    "camera_left": 3,
    "camera_right": 5,
}


def driver_cameras(names):
    required = {"camera_front", "camera_left", "camera_right"}
    if missing := required - set(names):
        raise ValueError(f"Missing driver cameras: {sorted(missing)}")
    selected = {k: v for k, v in CAMERAS.items() if k in names}
    if len(selected) not in (3, 5):
        raise ValueError("The front-left and front-right cameras must be supplied as a pair")
    return selected


def step_count(counts, interval, steps, *, first_frame_end_us):
    selected = driver_cameras(counts)
    start, stop = interval
    # AlpaSim AUTO + SensorSim starts at the earliest selected shutter close.
    # The rig trajectory uses a half-open range, so stop itself is unavailable.
    policy_start = min(first_frame_end_us[name] for name in selected)
    if not start < policy_start < stop:
        raise ValueError("First driver exposure ends outside the rig trajectory")
    complete_ticks = (stop - 1 - policy_start) // TICK_US
    limit = min(complete_ticks, min(counts[k] for k in selected) - 1)
    steps = limit if steps is None else steps
    if not WARMUP + 2 <= steps <= limit:
        raise ValueError(
            f"Need {WARMUP + 2}..{limit} simulation steps, including 2.2 s of recorded history"
        )
    return steps


def scene_plan(report, steps=None):
    counts = report["frame_counts"]
    return {
        "clip": report["scene_id"],
        "uuid": str(UUID(report["uuid"])),
        "steps": step_count(
            counts, report["trajectory_us"], steps, first_frame_end_us=report["first_frame_end_us"]
        ),
        "camera_ids": driver_cameras(counts),
        "tick_us": TICK_US,
        "warmup": WARMUP,
    }


def driver_environment(config, model):
    fields = {"env_script", "alpasim_root", "alpasim_python", "nurec_root", "cache"}
    fields.update(f"{model}_{key}" for key in ("python", "root", "weights"))
    env = load_environment(config, fields=fields)
    required = fields - {"env_script", "cache"}
    if missing := required - env.keys():
        raise ValueError(f"Missing runtime settings: {sorted(missing)}")
    for key in required:
        p = Path(env[key])
        if not (p.is_file() if key.endswith("_python") else p.is_dir()):
            raise ValueError(f"Check environment.{key}: {p}")
    return env


def check_driver_environment(env, model, out, cameras=None):
    """Import the real service stack before spending GPU time on reconstruction."""
    job = {
        "model": model,
        "environment": env,
        "output": str(out),
        "driver_gpu": env["gpu"],
        "camera_ids": driver_cameras(
            cameras if cameras is not None else ("camera_front", "camera_left", "camera_right")
        ),
    }
    write(out / "request.json", job)
    launch("driver-check", job, env, out / "runtime")
    if not read(out / "driver-check.json").get("verified"):
        raise ValueError("Incomplete driver environment check")
    return f"{model} SDK, weight shards, Driver configuration and closed-loop service imports"


def driving_options(args):
    nav = "Continue straight." if args.navigation is None else args.navigation.strip()
    seed = 23300 if args.seed is None else args.seed
    if not nav or ("{distance}" in nav) != (args.distance is not None):
        raise ValueError("Provide navigation text and use --distance only with {distance}")
    if (
        (args.distance is not None and args.distance < 0)
        or seed < 0
        or (args.driver_gpu is not None and args.driver_gpu < 0)
    ):
        raise ValueError("Distance, seed and GPU index must be nonnegative")
    if args.steps is not None and args.steps < WARMUP + 2:
        raise ValueError(f"--steps requires at least {WARMUP + 2} ticks")
    return {
        "model": args.model,
        "navigation": nav,
        "distance": args.distance,
        "seed": seed,
        "steps": args.steps,
        "driver_gpu": args.driver_gpu,
    }


def run_closed_loop(args):
    options = driving_options(args)
    env = driver_environment(args.config, args.model)
    artifact = read(args.artifact) if args.artifact else None
    if args.artifact and (
        not isinstance(artifact, dict)
        or artifact.get("status") != "verified"
        or not artifact.get("sequence_id")
        or not artifact.get("sha256")
        or not artifact.get("usdz")
    ):
        raise ValueError("Expected a verified training artifact.json")
    scene = Path(artifact["usdz"]) if artifact else args.usdz
    return drive(scene, args.output, env, options, artifact=artifact, check_only=args.check_only)


def drive(scene, output, env, options, *, artifact=None, check_only=False):
    scene = Path(scene).expanduser().resolve(strict=True)
    out = fresh(output, scene)
    model = options["model"]
    details = dict(options, check_only=check_only, usdz=str(scene))
    with run_record(out, "closed-loop", details) as result:
        verified = verify(scene, out / "verification", env)
        if artifact and (
            verified["sha256"] != artifact["sha256"]
            or verified["scene_id"] != artifact["sequence_id"]
        ):
            raise ValueError("USDZ identity differs from artifact.json")
        job = {
            **details,
            **scene_plan(verified, options["steps"]),
            "output": str(out),
            "driver_gpu": env["gpu"] if options["driver_gpu"] is None else options["driver_gpu"],
            "environment": env,
        }
        write(out / "request.json", job)
        launch("closed-loop", job, env, out / "runtime")
        checked = read(out / "preflight.json")
        if not checked.get("verified") or checked["model"] != model:
            raise ValueError("Incomplete driver preflight")
        result.update(model=model, steps=job["steps"], preflight=str(out / "preflight.json"))
        if not check_only:
            rollout = read(out / "rollout.json")
            if not rollout.get("verified"):
                raise ValueError("Incomplete closed loop")
            video = make_video(rollout, out, out / "front.mp4")
            result.update(video=video["path"], asl=rollout["asl"], plans=len(rollout["plans"]))
    return out / ("preflight.json" if check_only else "front.mp4")
