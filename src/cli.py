"""Prepare recordings, train NuRec scenes and drive or replay them in AlpaSim."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import default_profile
from .environment import check as environment_check


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="alpasim-pipeline", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    env = commands.add_parser(
        "check-env", help="Check the external AlpaSim and NuRec runtimes on CPU"
    )
    profile = default_profile()
    environment_check.add_arguments(env, default=profile)
    viewer = commands.add_parser("viewer", help="Inspect a USDZ with the NVIDIA web viewer")
    viewer.add_argument("--config", type=Path, default=profile, help="Project YAML")
    viewer.add_argument("--usdz", type=Path, required=True, help="Existing USDZ scene")
    viewer.add_argument("--port", type=int, default=8080, help="Loopback port (default: 8080)")
    viewer.add_argument(
        "--full-overlays",
        action="store_true",
        help="Include Gaussian centers and ego-car mesh (large over SSH)",
    )
    descriptions = {
        "list": "List source recordings",
        "inspect": "Inspect one recording on CPU",
        "prepare": "Build rectified images, NCore or training inputs",
        "check": "Preview the training schedule or verify an input bundle without training",
        "resume": "Recover an interrupted fit or extend its total optimizer steps",
        "train": "Fit and verify a new scene on GPU",
        "verify": "Read an existing USDZ in the AlpaSim CPU environment",
        "closed-loop": "Drive a USDZ using Alpamayo 2 Super or Edge through AlpaSim",
        "replay": "Render the recorded trajectory on GPU and encode front.mp4",
        "run": "Reconstruct a scene. Stop at --until usdz, drive with --model, or replay by default",
    }
    for name, desc in descriptions.items():
        p = commands.add_parser(name, help=desc, description=desc)
        p.add_argument(
            "--config", type=Path, default=profile, help="Project YAML (configs/config.yaml)"
        )
        if name == "resume":
            p.add_argument("--run", type=Path, required=True, help="Existing trusted run directory")
            p.add_argument(
                "--iterations",
                type=int,
                help="New total step target (default: recover original run)",
            )
        if name in ("run", "resume"):
            # The launcher forwards all options except this exact switch.
            p.allow_abbrev = False
            p.add_argument(
                "--background",
                action="store_true",
                help="Detach the run and write its console log to <output>.log",
            )
        if name in ("list", "inspect", "prepare", "run"):
            p.add_argument("--dataset", help="Adapter name for --root or filter for --scenes")
            source = p.add_mutually_exclusive_group()
            source.add_argument("--root", type=Path, help="Recording or parent directory")
            if name != "list":
                source.add_argument("--scenes", type=Path, help="Input JSON manifest")
                p.add_argument("--sequence", help="Child name under the dataset root")
                p.add_argument("--start", type=int, help="First ordinal, zero-based")
                p.add_argument("--stop", type=int, help="Exclusive stop ordinal")
        if name != "list":
            p.add_argument(
                "--output",
                type=Path,
                required=name != "resume",
                help="New run directory outside the dataset",
            )
        if name in ("check", "prepare", "train", "run", "resume", "verify", "replay"):
            p.add_argument("--environment", type=Path, help=argparse.SUPPRESS)
        if name in ("check", "prepare", "train", "run"):
            from .config.training import RECIPES

            p.add_argument("--training", type=Path, help=argparse.SUPPRESS)
            p.add_argument(
                "--recipe", choices=RECIPES, help="Override training.recipe for this run"
            )
            p.add_argument("--iterations", type=int, help="Total optimizer steps")
        if name in ("check", "train"):
            p.add_argument(
                "--inputs", required=name == "train", type=Path, help="Training inputs.json"
            )
        if name == "check":
            p.add_argument(
                "--official", action="store_true", help="Also parse the recipe with installed NuRec"
            )
        if name in ("prepare", "run"):
            targets = ("geometry", "ncore", "inputs")
            p.add_argument(
                "--until",
                choices=targets + ("usdz",) if name == "run" else targets,
                default="geometry" if name == "prepare" else "inputs",
                help="Stop after verified USDZ export with --until usdz"
                if name == "run"
                else "Last preprocessing stage (default: geometry)",
            )
            p.add_argument("--cache", type=Path, help="Shared stage directory outside the dataset")
            p.add_argument(
                "--workers", type=int, default=4, help="CPU workers for image preparation"
            )
            p.add_argument("--batch-size", type=int, default=4, help="Segmentation batch size")
            p.add_argument("--segment-device", default="cpu", choices=("cpu", "cuda"))
            p.add_argument(
                "--cpu-only",
                action="store_true",
                help="Disable all GPU stages",
            )
        if name == "closed-loop":
            scene = p.add_mutually_exclusive_group(required=True)
            scene.add_argument("--usdz", type=Path)
            scene.add_argument("--artifact", type=Path, help="Verified artifact.json from training")
        if name in ("closed-loop", "run"):
            p.add_argument("--model", required=name == "closed-loop", choices=("edge", "super"))
            p.add_argument(
                "--navigation",
                default=None,
                help="Navigation text. Use {distance} for remaining meters.",
            )
            p.add_argument("--distance", type=int, help="Initial meters for {distance}")
            p.add_argument(
                "--steps", type=int, help="Simulation ticks at 10 Hz, including 22 warm-up ticks"
            )
            p.add_argument(
                "--driver-gpu",
                type=int,
                help="GPU index for model inference (defaults to environment.gpu)",
            )
            p.add_argument("--seed", type=int, help="Driver seed (default 23300)")
        if name == "closed-loop":
            p.add_argument(
                "--check-only",
                action="store_true",
                help="Validate the scene and external services on CPU, without starting a rollout",
            )
        if name in ("verify", "replay"):
            p.add_argument("--usdz", required=True, type=Path)
            p.add_argument("--expected", type=Path, help="Optional NCore verification.json")
    return root


def _dataset(args):
    from .config.data import load_config

    if args.scenes:
        from .data import select_recording

        return select_recording(
            args.scenes,
            args.config,
            dataset=args.dataset,
            sequence=args.sequence,
            start=args.start,
            stop=args.stop,
        )
    return load_config(
        args.config,
        dataset=args.dataset,
        root=args.root,
        sequence=args.sequence,
        start=args.start,
        stop=args.stop,
    )


def _inspect(args):
    from .data import create_adapter
    from .data.inspection import save_reports, summarize

    cfg = _dataset(args)
    reader = create_adapter(cfg)
    recording = reader.sequence_path()
    output = args.output.expanduser().resolve()
    if output.is_relative_to(recording) or output.is_relative_to(cfg.root):
        raise ValueError("Choose a report directory outside the source root")
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new directory")
    scene = reader.read_sequence()
    report = summarize(scene)
    save_reports(scene, report, output)
    print(f"{report['status'].upper()}  {scene.adapter} / {scene.sequence_id}")
    print(
        f"{report['frame_count']} frames, {report['camera_count']} cameras, "
        f"{report['image_count']} images, {report['source_pose_count']} source poses"
    )
    print(
        f"OD: {report['od_boxes']} boxes, {report['od_tracks']} tracks, "
        f"{report['od_unavailable_frames']} unavailable frames, {report['od_empty_frames']} empty frames"
    )
    print(
        f"{len(report['errors'])} errors, {len(report['warnings'])} warnings. Report: {output / 'inspection.json'}"
    )
    for d in (report["errors"] + report["warnings"])[:5]:
        location = " ".join(
            f"{key}={d[key]}" for key in ("frame", "camera", "path") if d[key] is not None
        )
        print(f"{d['level']} {d['code']} {location} {d['message']}", file=sys.stderr)
    return 1 if report["errors"] else 0


def _profile(args):
    from .config.training import load_training_config

    overrides = {
        k: getattr(args, k) for k in ("iterations", "recipe") if getattr(args, k) is not None
    }
    return load_training_config(args.training or args.config, overrides)


def _prepare(args, output, env, config, profile):
    from .data.prepare import prepare

    options = {
        "until": args.until,
        "cache": args.cache,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "device": args.segment_device,
        "cpu_only": args.cpu_only,
    }
    if args.command == "run":
        from .pipeline.runner import run

        if args.model:
            from .simulation.closed_loop import driver_environment, driving_options

            options["driving"] = driving_options(args)
            options["driver_env"] = driver_environment(args.environment or args.config, args.model)
        elif any(
            getattr(args, k) is not None
            for k in ("navigation", "distance", "steps", "seed", "driver_gpu")
        ):
            raise ValueError("Driver options require --model edge or --model super")
        return run(config, profile, output, env, **options)
    inputs = prepare(config, profile, output, env, **options)
    return {
        "sequence": inputs["sequence_id"],
        "until": inputs["until"],
        "inputs": str(output / "inputs.json"),
    }


def _training(args, output, env, inputs, profile):
    from .training.train import check, train

    if args.command == "train":
        from .pipeline.artifacts import write

        write(output / "inputs.json", inputs)
        return train(profile, inputs, output, env)
    recipe = check(profile, inputs, output, env, official=args.official)
    return {
        "recipe": recipe["profile"]["recipe"],
        "iterations": recipe["iterations"],
        "official": recipe["official"],
        "densify_end": recipe["native"]["model.strategy.add.end_iteration"],
    }


def _simulation(args, output, env, expected):
    from .simulation.reader import verify
    from .simulation.replay import replay

    if args.command == "replay":
        return {"replay": str(replay(args.usdz, output, env, expected=expected))}
    report = verify(args.usdz, output, env, expected)
    return {
        "scene": report["scene_id"],
        "cameras": report["frame_counts"],
        "objects": report["traffic_objects"],
    }


def _background(argv, output):
    """Submit the normal foreground CLI in a new session with no terminal streams."""
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_name(output.name + ".log")
    command = [sys.executable, "-u", "-m", "alpasim_pipeline"]
    command.extend(arg for arg in argv if arg != "--background")
    # Exclusive creation also prevents two submissions racing to create one run.
    with log.open("xb") as stream:
        job = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Submitted background job PID={job.pid}. Check the status file for completion.")
    print(f"Log: {log}\nStatus: {output / 'status.json'}")
    return 0


def _stages(args, argv):
    from functools import partial

    from .config.environment import load_environment
    from .pipeline.artifacts import fresh, output_path, read, run_record

    # Validate the command and source paths before creating a new run directory.
    name = args.command
    if name == "run" and args.until == "usdz" and (args.cpu_only or args.model):
        raise ValueError(
            "--until usdz needs GPU training and cannot be combined with --cpu-only or --model"
        )
    from .config.training import STATIC

    profile = _profile(args) if name in {"prepare", "run", "check", "train"} else None
    env = {}
    if (
        name in {"train", "resume", "replay", "verify"}
        or (name == "check" and args.official)
        or (name in {"prepare", "run"} and args.until != "geometry")
    ):
        fields = {"env_script"}
        if name in {"train", "resume", "verify", "replay"} or (
            name == "run" and (not args.cpu_only or args.model)
        ):
            fields.update({"alpasim_root", "alpasim_python"})
        if name != "verify":
            fields.update({"nurec_root", "nurec_python", "cache"})
        if (
            name in {"prepare", "run"}
            and args.until in {"inputs", "usdz"}
            and profile["recipe"] != STATIC
        ):
            fields.update({"segmentation_python", "segmentation_weights"})
        env = load_environment(args.environment or args.config, fields=fields)
    sources = []
    if name in ("prepare", "run"):
        config = _dataset(args)
        sources.append(config.root)
        if args.cache and args.cache.resolve().is_relative_to(config.root):
            raise ValueError("Cache must be outside the source root")
        execute = partial(_prepare, config=config, profile=profile)
    elif name == "resume":
        from .training.resume import continue_training, plan

        inputs, profile, resume = plan(args.run, args.iterations)
        source = args.run.expanduser().resolve()
        sources.append(source)
        if not args.output:
            args.output = source.with_name(f"{source.name}-resume-{profile['iterations']}")
        execute = partial(continue_training, inputs=inputs, profile=profile, resume=resume)
    elif name in ("check", "train"):
        inputs = read(args.inputs) if args.inputs else None
        if inputs is not None and (not isinstance(inputs, dict) or not inputs):
            raise ValueError("Expected a nonempty training input mapping")
        execute = partial(_training, inputs=inputs, profile=profile)
    else:
        execute = partial(_simulation, expected=read(args.expected) if args.expected else None)

    if name in ("run", "resume") and args.background:
        return _background(argv, output_path(args.output, *sources))
    output = fresh(args.output, *sources)
    details = {k: str(v) for k, v in vars(args).items() if v is not None}
    with run_record(output, name, details) as result:
        result.update(execute(args, output, env))
    print(f"Completed {name} in {output}")
    for key, val in result.items():
        print(f"{key}: {val}")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser().parse_args(argv)
    try:
        if args.command == "viewer":
            from .simulation.viewer import serve

            try:
                serve(args.usdz, args.config, args.port, full_overlays=args.full_overlays)
            except KeyboardInterrupt:
                print("Scene viewer stopped.")
                return 130
            return 0
        if args.command == "check-env":
            return environment_check.check_environment(args.environment, args.model)
        if args.command == "closed-loop":
            from .simulation.closed_loop import run_closed_loop

            report = run_closed_loop(args)
            print("CPU preflight passed" if args.check_only else "Closed loop verified", report)
            return 0
        if args.command == "list":
            from .config.data import load_config
            from .data import create_adapter

            reader = create_adapter(load_config(args.config, dataset=args.dataset, root=args.root))
            for name in reader.list_sequences():
                print(name)
            return 0
        if args.command == "inspect":
            return _inspect(args)
        return _stages(args, argv)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
