"""Compare rectified JPEG references with native NuRec PNGs on CPU.

This optional tool runs from a source checkout or as a standalone file.
Install the two dependencies listed in tool/requirements.txt.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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


def _native_frames(folder):
    """Read native NuRec output, including archived render directories."""
    root = Path(folder)
    color = root / "color"
    if not color.is_dir():
        raise ValueError(f"No native color frames under {root}")
    available = {p.name for p in color.iterdir() if p.is_dir()}
    frames = []
    for camera in sorted(available):
        for row in read(color / camera / "timestamps.json"):
            name = row["file_name"]
            if Path(name).name != name or not name.lower().endswith(".png"):
                raise ValueError(f"Invalid render filename: {name}")
            frames.append(
                {
                    "camera": camera,
                    "frame": row["source_frame_idx"],
                    "start_us": row["frame_start_timestamp_us"],
                    "end_us": row["frame_end_timestamp_us"],
                    "path": str((color / camera / name).relative_to(root)),
                    "offset_left_m": 0,
                }
            )
    if not frames:
        raise ValueError("No rendered observations")
    return frames


def pair_frames(manifest, replay):
    manifest = Path(manifest)
    data = read(manifest)
    replay = Path(replay)
    if replay.is_dir() and not (replay / "replay.json").is_file():
        # A native NuRec directory has no scene metadata. Require the caller
        # to pick the original trajectory explicitly when an offset was recorded.
        info = replay / "rendered.json"
        if info.exists():
            args = read(info)["request"]["args"]
            if "--rig-translation-offset" in args:
                idx = args.index("--rig-translation-offset")
                if any(float(x) for x in args[idx + 1 : idx + 4]):
                    raise ValueError("Offset render directories cannot be scored as recorded views")
        frames = _native_frames(replay)
        root = replay
    else:
        idx = replay / "replay.json" if replay.is_dir() else replay
        rendered = read(idx)
        if rendered["sequence_id"] != data["sequence_id"]:
            raise ValueError("Replay belongs to a different sequence")
        frames = rendered["frames"]
        root = idx.parent
    refs = {}
    for row in data["rows"]:
        key = row["name"], row["frame"]
        if key in refs:
            raise ValueError(f"Duplicate reference: {key}")
        refs[key] = row
    if not refs:
        raise ValueError("Empty reference manifest")
    candidates = defaultdict(list)
    excluded = []
    for row in frames:
        if row.get("offset_left_m", 0) != 0:
            excluded.append(
                {"camera": row["camera"], "frame": row["frame"], "reason": "offset_view"}
            )
        else:
            candidates[row["camera"], row["frame"]].append(row)
    pairs = []
    errors = []
    for key in sorted(set(refs) | set(candidates)):
        camera, frame = key
        row = refs.get(key)
        match = candidates[key]
        if row is None:
            reason = "unexpected_render"
        elif not match:
            reason = "missing_render"
        elif len(match) != 1:
            reason = "duplicate_render"
        else:
            r = match[0]
            start, end = r["start_us"], r["end_us"]
            stamp = row["timestamp_us"]
            source = (manifest.parent / row["path"]).resolve()
            target = (root / r["path"]).resolve()
            if not (start <= stamp <= end and 0 <= end - start <= 1):
                reason = "timestamp_mismatch"
            elif not source.is_file() or not target.is_file():
                reason = "missing_file"
            elif (
                Path(row["path"]).is_absolute()
                or not source.is_relative_to(manifest.parent.resolve())
                or source.suffix.lower() not in {".jpg", ".jpeg"}
            ):
                reason = "invalid_reference_path"
            elif (
                Path(r["path"]).is_absolute()
                or not target.is_relative_to(root.resolve())
                or target.suffix.lower() != ".png"
            ):
                reason = "invalid_render_path"
            elif r.get("source_frame", row["source_frame"]) != row["source_frame"]:
                reason = "source_frame_mismatch"
            else:
                pairs.append(
                    {
                        "camera": camera,
                        "frame": frame,
                        "source_frame": row["source_frame"],
                        "timestamp_us": stamp,
                        "width": row["width"],
                        "height": row["height"],
                        "source": str(source),
                        "render": str(target),
                        "source_sha256": row.get("sha256"),
                    }
                )
                continue
        errors.append({"camera": camera, "frame": frame, "reason": reason})
    return {
        "sequence_id": data["sequence_id"],
        "expected": len(refs),
        "pairs": pairs,
        "errors": errors,
        "excluded": excluded,
    }


def score(ref, pred):
    import cv2 as cv
    import numpy as np

    if ref.shape != pred.shape or ref.ndim != 3 or ref.shape[-1] != 3 or min(ref.shape[:2]) < 11:
        raise ValueError("Expected matching color images at least 11x11 pixels")
    if ref.dtype != np.uint8 or pred.dtype != np.uint8:
        raise ValueError("Expected 8-bit images")
    mse = float(np.square(ref.astype(np.float32) - pred).mean(dtype=np.float64))

    def window(x):
        return cv.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    def gradient(x):
        gx = cv.Sobel(x, cv.CV_32F, 1, 0)
        gy = cv.Sobel(x, cv.CV_32F, 0, 1)
        return float(cv.magnitude(gx, gy)[1:-1, 1:-1].mean(dtype=np.float64))

    x, y = [cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype(np.float32) for a in (ref, pred)]
    u, v = window(x), window(y)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    value = (
        (2 * u * v + c1)
        * (2 * (window(x * y) - u * v) + c2)
        / ((u * u + v * v + c1) * (window(x * x) - u * u + window(y * y) - v * v + c2))
    )
    # Infinity is not a JSON number. Preserve exact matches explicitly.
    return {
        "psnr_db": float(10 * np.log10(255**2 / mse)) if mse else None,
        "identical": mse == 0,
        "ssim_y": float(value.mean(dtype=np.float64)),
        "mean_sobel_ref": gradient(x),
        "mean_sobel_render": gradient(y),
    }


def _measure(row):
    import cv2 as cv

    try:
        if row["source_sha256"] and sha256(row["source"]) != row["source_sha256"]:
            raise ValueError("reference_hash_mismatch")
        x, y = [cv.imread(row[key], cv.IMREAD_UNCHANGED) for key in ("source", "render")]
        if x is None or y is None:
            raise ValueError("invalid_image")
        if y.ndim == 3 and y.shape[-1] == 4:
            y = y[:, :, :3]
        if x.shape != (row["height"], row["width"], 3) or y.shape != x.shape:
            raise ValueError("shape_mismatch")
        return dict(row, **score(x, y))
    except (OSError, ValueError, cv.error) as error:
        return {"camera": row["camera"], "frame": row["frame"], "reason": str(error)}


def evaluate(manifest, replay, output, *, workers=4):
    import cv2 as cv
    import numpy as np

    cv.setNumThreads(1)
    report = pair_frames(manifest, replay)
    source_root = Path(manifest).parent.resolve()
    render_root = (Path(replay) if Path(replay).is_dir() else Path(replay).parent).resolve()
    pairs = report.pop("pairs")
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(_measure, pairs):
            if "reason" in item:
                report["errors"].append(item)
            else:
                # Each report path is relative to its own input so the report
                # can be moved without disclosing machine-specific mount points.
                item["source"] = str(Path(item["source"]).relative_to(source_root))
                item["render"] = str(Path(item["render"]).relative_to(render_root))
                results.append(item)
    summary = {}
    for name in [*sorted({r["camera"] for r in results}), "all"]:
        group = [r for r in results if name == "all" or r["camera"] == name]
        if not group:
            continue

        def mean(key, group=group):
            return float(np.mean([r[key] for r in group]))

        exact = sum(r["identical"] for r in group)
        base = mean("mean_sobel_ref")
        summary[name] = {
            "n": len(group),
            "psnr_db": None if exact else mean("psnr_db"),
            "identical": exact,
            "ssim_y": mean("ssim_y"),
            "sobel_ratio": mean("mean_sobel_render") / base if base else None,
        }
    passed = not report["errors"] and len(results) == report["expected"]
    return write(
        Path(output) / "quality.json",
        dict(
            report,
            passed=passed,
            matched=len(results),
            protocol="RGB PSNR in dB averaged per frame, null for positive infinity with exact matches. SSIM-Y 11x11 Gaussian sigma 1.5 valid. Mean Sobel magnitude ratio. No LPIPS.",
            summary=summary,
            frames=results,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Rectified image manifest.json"
    )
    parser.add_argument(
        "--replay",
        required=True,
        type=Path,
        help="replay.json, its directory, or a native NuRec render directory",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh directory outside both input trees"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel image comparisons (default 4)"
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        manifest = args.manifest.expanduser().resolve(strict=True)
        replay = args.replay.expanduser().resolve(strict=True)
        output = args.output.expanduser().resolve()
        render_root = replay if replay.is_dir() else replay.parent
        if output.is_relative_to(manifest.parent) or output.is_relative_to(render_root):
            raise ValueError("Select an output directory outside both input trees")
        output.mkdir(parents=True, exist_ok=False)
        state = {"command": "evaluate", "created_at": now(), "workers": args.workers}
        status = output / "status.json"
        write(status, dict(state, status="running"))
        try:
            report = evaluate(manifest, replay, output, workers=args.workers)
        except Exception as exc:
            write(status, dict(state, status="failed", error=str(exc)))
            raise
        passed = report["passed"]
        matched, expected = report["matched"], report["expected"]
        summary = report["summary"].get("all", {})
        write(status, dict(state, status="complete" if passed else "failed", result=summary))
        print(f"Matched {matched}/{expected} frames. Report saved to {output / 'quality.json'}")
        if not passed:
            print(
                f"{len(report['errors'])} errors. Review quality.json for details.", file=sys.stderr
            )
            return 1
        for key, value in summary.items():
            print(f"{key}: {value}")
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
