"""NuRec child entry point. Import vendor packages only inside this interpreter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Vendor Python runs this file directly without the project's editable install.
# The parent package is src in a checkout and alpasim_pipeline in a wheel.
if not __package__:
    __package__ = ".".join(Path(__file__).resolve().parts[-3:-1])


def run(request: dict, output: Path) -> None:
    # NuRec removes its absolute project root on startup. Keep the apps
    # namespace reachable via its own working directory.
    sys.path.insert(0, "")
    from nurec.config.parse import dump_config, parse_typed_config

    recipe, args = request["recipe"], request["args"]
    cfg = parse_typed_config(recipe, args)
    dump_config(str(output / "official.yaml"), cfg)
    steps = request["iterations"]
    resume = request.get("continuation", {})
    if not (
        cfg.dataset.n_samples_per_epoch == steps
        and cfg.trainer.max_steps == request["native"]["trainer.max_steps"]
        and (
            cfg.trainer.max_steps == steps
            or (cfg.trainer.max_steps == -1 and cfg.trainer.max_epochs == 1 and not resume)
        )
        and cfg.trainer.max_epochs == request["native"]["trainer.max_epochs"]
        and cfg.trainer.world_size
        == cfg.trainer.device_count
        == cfg.datamodule.train_batch_size
        == 1
        and cfg.trainer.training_step_scaling_factor == cfg.trainer.batch_size_scaling_factor == 1
        and cfg.checkpoint.every_n_train_steps == request["checkpoint_interval"]
        and cfg.checkpoint.save_on_train_epoch_end
        and cfg.checkpoint.artifact.enabled
        and cfg.mode == "train"
        and cfg.resume == resume.get("checkpoint")
        and not cfg.resume_weights_only
        and not cfg.checkpoint.strip_optimizer
        and Path(cfg.out_dir) == output / "runs"
        and list(cfg.dataset.camera_ids) == list(cfg.dataset.train_camera_ids) == request["cameras"]
        and not cfg.dataset.lidar_ids
        and not cfg.dataset.use_real_lidar_rays
        and cfg.dataset.path == request["native"]["dataset.path"]
    ):
        raise ValueError("Resolved NuRec settings differ from the requested single-GPU NuRec run")
    if not request["native"]["dataset.aux_data"]:
        init = cfg.model.layers["background"].initialization
        if (
            cfg.dataset.aux_data
            or init.name != "ply"
            or not init.translate_world_to_nurec
            or init.path != request["native"]["model.layers.background.initialization.path"]
        ):
            raise ValueError("Unexpected static Gaussian initializer")
    elif not cfg.dataset.aux_data:
        raise ValueError("Dynamic Car2Sim requires semantic inputs")
    for stage in ("add", "relocate", "perturb"):
        resolved = getattr(cfg.model.strategy, stage)
        for key in ("start_iteration", "end_iteration", "frequency"):
            name = f"model.strategy.{stage}.{key}"
            if name in request["native"] and getattr(resolved, key) != request["native"][name]:
                raise ValueError(f"Official schedule differs for {name}")
    if request["action"] == "check":
        return

    from ..training.compat import train_with_observed_steps

    actual = train_with_observed_steps(recipe, args, resume=resume)
    if actual != steps:
        raise RuntimeError(f"Expected {steps} optimizer steps, completed {actual}")
    artifacts = list((output / "runs").glob("*/artifacts/last.usdz"))
    if len(artifacts) != 1:
        raise RuntimeError("Expected exactly one new last.usdz")
    from nurec.utils.io.export.render import render

    render(
        args=[
            "--artifact-path",
            str(artifacts[0]),
            "--output-dir",
            str(output / "smoke"),
            "--camera-id",
            request["front"],
            "--frame-index",
            str(request["frame_index"]),
            "--image-format",
            "png",
        ],
        standalone_mode=False,
    )
    (output / "observed.json").write_text(json.dumps({"steps": actual}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    run(json.loads(path.read_bytes()), path.parent)
