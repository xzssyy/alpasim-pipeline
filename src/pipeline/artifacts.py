"""File identity, atomic stage completion and non-destructive run directories."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, payload):
    """Publish complete JSON, even when the run fails during serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    t = now()
    doc = {"created_at": t, "updated_at": t, "recorded_at": t, **payload}
    temp.write_text(
        json.dumps(doc, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)
    return doc


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            digest.update(part)
    return digest.hexdigest()


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False, default=str).encode()
    ).hexdigest()


def files(root, pattern="*"):
    root = Path(root)
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob(pattern)) if p.is_file()}


def version():
    return fingerprint(files(Path(__file__).resolve().parents[1], "*.py"))


def output_path(path, *sources):
    path = Path(path).expanduser().resolve()
    if any(path.is_relative_to(Path(src).resolve()) for src in sources if src):
        raise ValueError(f"Output must be outside the source directory: {path}")
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    return path


def fresh(path, *sources):
    path = output_path(path, *sources)
    path.mkdir(parents=True, exist_ok=False)
    return path


@contextmanager
def run_record(root, command, details):
    """Leave a machine-readable failure record without certifying partial artifacts."""
    path = Path(root) / "status.json"
    if path.exists():
        raise FileExistsError(path)
    state = {"command": command, "created_at": now(), "version": version(), "details": details}
    write(path, dict(state, status="running"))
    result = {}
    try:
        yield result
    except BaseException as error:
        write(path, dict(state, status="failed", error=str(error), result=result))
        raise
    write(path, dict(state, status="complete", result=result))


def cached(root, stage, key, build):
    """Only reuse a complete, byte-identical stage. Keep partial attempts for diagnosis."""
    base = Path(root) / stage / fingerprint([version(), key])
    for marker in sorted(base.glob("*/complete.json")):
        try:
            data = read(marker)
            location = marker.parent / "data"
            if data["files"] and data["files"] == files(location):
                return location, True
        except (OSError, ValueError, KeyError):
            continue
    attempt = base / uuid4().hex
    location = attempt / "data"
    location.mkdir(parents=True)
    build(location)
    inventory = files(location)
    if not inventory:
        raise ValueError(f"{stage} did not produce any files")
    write(
        attempt / "complete.json",
        {"stage": stage, "version": version(), "inputs": fingerprint(key), "files": inventory},
    )
    return location, False
