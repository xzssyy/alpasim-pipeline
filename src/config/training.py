"""Validate training profiles without importing a renderer or training framework."""

from __future__ import annotations

import json
import re

import yaml

from . import _check_fields, _integer, _name, read_profile

ADVANCED = {
    "densify_start",
    "densify_end",
    "densify_interval",
    "checkpoint_interval",
    "max_gaussians",
    "train_workers",
    "val_workers",
    "log_interval",
}
DYNAMIC = "car2sim_lidarfree"
STATIC = "static_3dgut"
RECIPES = (DYNAMIC, STATIC)
FIELDS = {"recipe", "iterations", "point_cloud", "cameras", "seed", "advanced", "native"}
_NATIVE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")


def load_training_config(config, overrides=None) -> dict:
    """Merge explicit CLI settings over the profile, preserving nested overrides."""
    try:
        raw = config if isinstance(config, dict) else read_profile(config)
        raw = raw.get("training", raw)
        # Flat profiles in existing request.json files are self-contained.
        # Resolve a named preset only when reading the shared project YAML.
        raw = dict(raw)
        presets = raw.pop("presets", None)
        overrides = overrides or {}
        recipe = overrides.get("recipe", raw.get("recipe", DYNAMIC))
        if recipe not in RECIPES:
            raise ValueError(f"Unknown training recipe: {recipe!r}")
        layers = [raw]
        if presets is not None:
            _check_fields(presets, set(RECIPES), "presets")
            if recipe not in presets:
                raise ValueError(f"Missing training preset: {recipe}")
            _check_fields(presets[recipe], FIELDS - {"recipe"}, recipe)
            layers.append(presets[recipe])
        elif "recipe" in raw and raw["recipe"] != recipe:
            raise ValueError("Cannot change recipe on a resolved training profile")
        layers.append(overrides)
        data = {
            "recipe": recipe,
            "iterations": 3200 if recipe == STATIC else 30000,
            "point_cloud": "visual",
            "cameras": None,
            "seed": 42,
            "advanced": {},
            "native": {},
        }
        for layer in layers:
            _check_fields(layer, FIELDS, "training")
            for key, val in layer.items():
                if key in ("advanced", "native"):
                    if not isinstance(val, dict) or any(not isinstance(k, str) for k in val):
                        raise ValueError(f"{key} must be a string-keyed mapping")
                    data[key].update(val)
                else:
                    data[key] = val
        _integer(data["iterations"], "iterations", 1)
        _integer(data["seed"], "seed", 0)
        if data["point_cloud"] != "visual":
            raise ValueError(
                "Only visual fusion is implemented. External point clouds and LiDAR require a provider."
            )
        cameras = data["cameras"]
        if cameras is not None:
            if not isinstance(cameras, list) or not cameras:
                raise ValueError("cameras must be null or a nonempty list")
            for name in cameras:
                _name(name, "camera")
            if len(set(cameras)) != len(cameras):
                raise ValueError("Duplicate training camera")
        _check_fields(data["advanced"], ADVANCED, "advanced")
        for key, value in data["advanced"].items():
            if value is not None:
                _integer(value, key, 0 if key.endswith("_workers") else 1)
        for key, value in data["native"].items():
            if not _NATIVE_KEY.fullmatch(key):
                raise ValueError(f"Invalid native key {key!r}. Use dotted field names.")
            if isinstance(value, dict) or any(key.startswith(k + ".") for k in data["native"]):
                raise ValueError(f"Use one dotted native key per leaf: {key}")
            # The caller supplies data, not executable OmegaConf interpolations.
            if "${" in json.dumps(value, allow_nan=False):
                raise ValueError(f"Native expressions are not supported: {key}")
        return data
    except (TypeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid training profile: {exc}") from exc
