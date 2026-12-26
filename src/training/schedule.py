"""Map the 30k Car2Sim reference clock to a single-GPU training budget."""

from __future__ import annotations

from math import isqrt


def checkpoint_interval(steps: int, requested: int) -> int:
    """NuRec 26.10 requires a divisor. Prefer the larger spacing on ties."""
    if type(requested) is not int or requested < 1:
        raise ValueError("Checkpoint interval must be positive")
    divisors = {d for i in range(1, isqrt(steps) + 1) if steps % i == 0 for d in (i, steps // i)}
    return min(divisors, key=lambda d: (abs(requested - d), -d))


def static_schedule(steps: int) -> dict:
    """The static preset uses absolute MCMC milestones even for short clips."""
    values = {
        "trainer.max_steps": steps,
        "dataset.n_samples_per_epoch": steps,
        "checkpoint.every_n_train_steps": steps,
        "model.strategy.perturb.end_iteration": steps,
    }
    for stage in ("add", "relocate"):
        prefix = f"model.strategy.{stage}"
        values[f"{prefix}.start_iteration"] = 500
        values[f"{prefix}.end_iteration"] = 25000
        values[f"{prefix}.frequency"] = 100
    return values


def scaled_schedule(steps: int) -> dict:
    """Scale step positions. Preserve the native optimizer's sample-based formulas."""
    if type(steps) is not int or steps < 1:
        raise ValueError("iterations must be a positive integer")

    def scale(value: int) -> int:
        return max(1, round(value * steps / 30000))

    # Keep end positions easy to audit at normal budgets. Tiny smoke runs
    # need finer granularity so they still have a final refinement window.
    quantum = 100 if steps >= 1000 else 1
    end = round(25000 * steps / (30000 * quantum)) * quantum
    start, stride, delay = scale(500), scale(100), scale(1000)
    if end >= steps or start + stride >= end:
        raise ValueError("Training budget is too short for the Car2Sim schedule")
    values = {
        "trainer.max_steps": steps,
        "dataset.n_samples_per_epoch": steps,
        "checkpoint.every_n_train_steps": steps,
        "model.strategy.perturb.end_iteration": steps,
        "model.strategy.relocate.max_invisible_steps": delay,
        "model.post_processing.b.scheduler_warmup_steps": start,
        "model.post_processing.b.scheduler_decay_max_steps": steps,
        "model.layers.dynamic_deformables.deformation_start_iteration": delay,
        "loss.semantic.start_step": delay,
        "loss.node_semantic_gaussians.start_step": delay,
    }
    for stage in ("add", "relocate"):
        prefix = f"model.strategy.{stage}"
        values[f"{prefix}.start_iteration"] = start
        values[f"{prefix}.end_iteration"] = end
        values[f"{prefix}.frequency"] = stride
    for layer in (
        "background",
        "road",
        "dynamic_rigids",
        "dynamic_deformables",
        "static_rigids",
        "traffic_light",
    ):
        prefix = f"model.layers.{layer}"
        values[f"{prefix}.progressive_training.increase_frequency"] = delay
        if layer in ("road", "background"):
            continue
        for key in ("track_albedo", "track_scale"):
            values[f"{prefix}.{key}.start_global_step"] = start
        if layer.startswith("dynamic_"):
            values[f"{prefix}.tracks_calib.start_global_step"] = start
    return values


def check_schedule(values: dict, steps: int, *, static=False) -> None:
    for key in (static_schedule if static else scaled_schedule)(steps):
        absolute = static and key.startswith(("model.strategy.add.", "model.strategy.relocate."))
        if (
            type(values[key]) is not int
            or values[key] < 1
            or (not absolute and values[key] > steps)
        ):
            raise ValueError(f"{key} must be an integer in [1, {steps}]")
    for stage in ("add", "relocate"):
        prefix = f"model.strategy.{stage}"
        start = values[f"{prefix}.start_iteration"]
        end = values[f"{prefix}.end_iteration"]
        freq = values[f"{prefix}.frequency"]
        if not start < end or (not static and end > steps) or (start // freq + 1) * freq >= end:
            raise ValueError(f"No active update inside {prefix} interval [{start}, {end}]")
    for key in ("dataset.n_samples_per_epoch", "trainer.max_steps"):
        if values[key] != steps:
            raise ValueError(f"{key} conflicts with iterations={steps}")
    for key, value in values.items():
        if key.endswith(("start_global_step", "warmup_steps")) and (
            type(value) is not int or value >= steps
        ):
            raise ValueError(f"{key} must leave time for training")
