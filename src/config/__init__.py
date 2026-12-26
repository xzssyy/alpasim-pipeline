"""Portable configuration for the Lingxi scene pipeline."""

import os
import re
import sys
from pathlib import Path, PureWindowsPath
from string import Template

import yaml


class StrictLoader(yaml.SafeLoader):
    """Keep PyYAML's safe types but reject ambiguous last-key-wins mappings."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node)
            line = key_node.start_mark.line + 1
            if not isinstance(key, str):
                raise TypeError(f"line {line}: expected a string key")
            if key in seen:
                raise ValueError(f"line {line}: duplicate key {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _check_fields(data: object, allowed: set[str], field: str) -> None:
    if not isinstance(data, dict):
        raise TypeError(f"{field}: expected a mapping")
    unknown = data.keys() - allowed
    if unknown:
        raise ValueError(f"{field}: unknown keys {', '.join(sorted(unknown))}")


def _name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}: expected a non-empty string")
    # Identifiers can become child names in source and output directories.
    if value in {".", ".."} or PureWindowsPath(value).drive or any(c in value for c in "/\\\x00"):
        raise ValueError(f"{field}: use a single name, not a path")
    return value


def _integer(value: object, field: str, minimum: int) -> int:
    # YAML booleans also pass isinstance(value, int).
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field}: expected an integer >= {minimum}")
    return value


PROFILE = Path("configs/config.yaml")
SECTIONS = {"environment", "adapter", "training"}


def default_profile() -> Path:
    """Use the checkout first, then the data file shipped in a wheel."""
    if PROFILE.is_file():
        return PROFILE
    checkout = Path(__file__).resolve().parents[2] / PROFILE
    return checkout if checkout.is_file() else Path(sys.prefix) / "share/alpasim-pipeline" / PROFILE


def read_profile(path):
    """Validate section names before selecting a stage. Never expand arbitrary YAML."""
    data = yaml.load(Path(path).expanduser().read_text(encoding="utf-8"), Loader=StrictLoader)
    if not isinstance(data, dict):
        raise TypeError("expected a mapping")
    if "environment" in data or "training" in data:
        _check_fields(data, SECTIONS, "config")
        missing = SECTIONS - data.keys()
        if missing:
            raise ValueError(f"Missing config sections: {', '.join(sorted(missing))}")
        if not isinstance(data["environment"], dict) or not isinstance(data["training"], dict):
            raise ValueError("environment and training must be mappings")
        _name(data["adapter"], "adapter")
    return data


def expand_path(value, field, variables=None):
    """Expand path variables only, with a non-executable fallback such as ${VAR:-$DEPS/x}."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{field}: expected a non-empty path")
    env = os.environ if variables is None else variables
    fallback = re.fullmatch(r"\$\{([a-zA-Z_]\w*):-(.*?)\}", value)
    if fallback:
        name, value = fallback.groups()
        if env.get(name, "").strip():
            return env[name]
        if not value:
            return None
    try:
        return Template(value).substitute({k: v for k, v in env.items() if v.strip()})
    except KeyError as err:
        raise ValueError(f"{field}: set the environment variable {err.args[0]} first") from err
