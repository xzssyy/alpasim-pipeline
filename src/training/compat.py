"""Process-local patches for the extracted NuRec 26.10 training runtime."""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch


def exposure_interval(start: int, stop: int, first: int, last: int) -> tuple[int, int]:
    """Preserve measured time inside a positive AlpaSim interval, in microseconds."""
    if start == stop:
        if start == first:
            stop += 1
        else:
            start -= 1
    if not first <= start < stop <= last:
        raise ValueError(f"Camera interval {start, stop} outside rig timeline {first, last}")
    return start, stop


def verify_restore(trainer, module, expected_step):
    """Check Lightning's restore and bind gsplat to the final CUDA parameters."""
    step = int(trainer.global_step)
    if step != expected_step or not any(opt.state for opt in trainer.optimizers):
        raise RuntimeError(f"Expected optimizer state at step {expected_step}, got step {step}")
    # NuRec 26.10 builds its MCMC indices in the CPU post-load hook. Lightning
    # then moves parameters to CUDA, leaving these unregistered indices behind.
    module.model.refresh_mcmc_scenes()
    print(f"[RESUME] Restored optimizer state at global step {step}", flush=True)


def train_with_observed_steps(recipe: str, args: list[str], *, resume=None) -> int:
    """Use a separate worker so installed classes and other jobs remain untouched."""
    import importlib

    from lightning_utilities.core.imports import RequirementCache

    available = RequirementCache.__bool__

    def scene_only(requirement):
        # Avoid optional text metrics and their model discovery in this offline job.
        if (requirement.requirement or "").startswith("transformers"):
            return False
        return available(requirement)

    with patch.object(RequirementCache, "__bool__", scene_only):
        importlib.import_module("torchmetrics")

    import nurec.datasets.ncore as nd
    import nurec.systems.gaussians as gs
    import pytorch_lightning as pl
    import torch
    from nurec.run import main

    importlib.import_module("gsplat.csrc")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Fit requires exactly one visible CUDA device")

    class OfflineMetric(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, *args, **kwargs):
            raise RuntimeError("LPIPS validation disabled for offline fitting")

    convert, to_pose = nd.to_torch, nd.se3_matrix_to_tquat
    from ..environment.nurec_runtime import STATIC_3DGUT

    read_rig = nd.NCOREDataSource.get_rig_trajectories
    read_classes = nd.NCOREDataSource.get_semantic_classes_map

    def optional_classes(source, *args, **kwargs):
        # The camera-only export has no auxiliary semantic shard.
        source._maybe_init_worker()
        if source.aux_loader is None:
            return None
        return read_classes(source, *args, **kwargs)

    original_fit = pl.Trainer.fit
    observed = []

    def local_tensor(value, *args, **kwargs):
        tensor = convert(value, *args, **kwargs)
        if tensor.dtype == torch.float64 and tensor.shape[-2:] == (4, 4) and "dtype" not in kwargs:
            return tensor.float()
        return tensor

    def local_pose(*args, **kwargs):
        return to_pose(*args, **kwargs).float()

    def export_rig(source):
        rig = read_rig(source)
        # CUDA projection uses local float32. Export the original global pose
        # directly in float64 to avoid rounding its translation twice.
        rig.T_world_base = convert(source.T_world_world_global, device="cpu", dtype=torch.float64)
        if rig.T_world_base.dtype != torch.float64 or not torch.isfinite(rig.T_world_base).all():
            raise ValueError("Invalid exported global transform")
        for collection in (rig.camera_calibrations, getattr(rig, "lidar_calibrations", None)):
            for calibration in (collection or {}).values():
                extrinsic = calibration.T_sensor_rig
                if extrinsic.shape != (4, 4) or not torch.isfinite(extrinsic).all():
                    raise ValueError("Invalid rig extrinsic")
                cast = extrinsic.float()
                torch.testing.assert_close(cast.double(), extrinsic.double(), atol=2e-7, rtol=0)
                calibration.T_sensor_rig = cast
        for trajectory in rig.rig_trajectories:
            timeline = trajectory.T_rig_world_timestamps_us
            first, last = int(timeline[0]), int(timeline[-1])
            for key, times in trajectory.cameras_frame_timestamps_us.items():
                pairs = [exposure_interval(a, b, first, last) for a, b in times.tolist()]
                trajectory.cameras_frame_timestamps_us[key] = times.new_tensor(pairs)
        return rig

    class VerifyRestore(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            verify_restore(trainer, pl_module, resume["start_step"])

    def record_fit(trainer, *args, **kwargs):
        if resume:
            if kwargs.get("ckpt_path") != resume["checkpoint"]:
                raise RuntimeError("NuRec did not select the requested checkpoint")
            trainer.callbacks.append(VerifyRestore())
        result = original_fit(trainer, *args, **kwargs)
        observed.append(int(trainer.global_step))
        return result

    with ExitStack() as patches:
        patches.enter_context(
            patch.object(gs, "LearnedPerceptualImagePatchSimilarity", OfflineMetric)
        )
        if recipe == STATIC_3DGUT:
            patches.enter_context(
                patch.object(nd.NCOREDataSource, "get_semantic_classes_map", optional_classes)
            )
        else:
            patches.enter_context(patch.object(nd, "to_torch", local_tensor))
            patches.enter_context(patch.object(nd, "se3_matrix_to_tquat", local_pose))
        patches.enter_context(patch.object(nd.NCOREDataSource, "get_rig_trajectories", export_rig))
        patches.enter_context(patch.object(pl.Trainer, "fit", record_fit))
        main(args=["--config-name", recipe, *args], standalone_mode=False)
    if len(observed) != 1:
        raise RuntimeError(f"Expected one completed trainer call, observed {observed}")
    return observed[0]
