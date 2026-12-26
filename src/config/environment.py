"""Resolve runtime paths without modifying the project YAML or the process environment."""

import os
from pathlib import Path

import yaml

from . import PROFILE, _check_fields, _integer, expand_path, read_profile

CONFIG_PATH = Path(__file__).resolve().parents[2] / PROFILE
PATHS = (
    "env_script",
    "nurec_root",
    "nurec_python",
    "alpasim_root",
    "alpasim_python",
    "segmentation_python",
    "segmentation_weights",
    "cache",
    "edge_python",
    "edge_root",
    "edge_weights",
    "super_python",
    "super_root",
    "super_weights",
)


def load_environment(path, *, deps=None, fields=None):
    if not path:
        return {}
    path = Path(path).expanduser().absolute()
    variables = dict(os.environ)
    if deps is not None:
        variables["DEPS"] = str(deps.expanduser().resolve())
    try:
        profile = read_profile(path)
        data = profile.get("environment", profile)
        _check_fields(data, set(PATHS) | {"gpu"}, "environment")
        result = {"gpu": _integer(data.get("gpu", 0), "gpu", 0)}
        for field in PATHS:
            if data.get(field) is None or (fields is not None and field not in fields):
                continue
            value = expand_path(data[field], f"environment.{field}", variables)
            if value is not None:
                # Keep the interpreter symlink so the virtual environment stays active.
                result[field] = str((path.parent / Path(value).expanduser()).absolute())
        return result
    except (TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def report_install(deps, **installed):
    """Check that the shared profile points at the installed paths, without rewriting it."""
    active = load_environment(CONFIG_PATH, deps=deps, fields=installed)
    for key, value in installed.items():
        if active.get(key) != str(value):
            print(f"[INFO] {key} resolves to {active.get(key)}. Installed at {value}.")
    print(f"Configuration unchanged. Export DEPS={deps.expanduser().resolve()} in this shell.")
