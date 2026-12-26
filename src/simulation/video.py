"""Encode the native front view and check the resulting decoded stream."""

from pathlib import Path


def make_video(replay, root, output, camera="camera_front", fps=None):
    import cv2 as cv
    import numpy as np

    rows = sorted(
        (r for r in replay["frames"] if r["camera"] == camera and not r.get("offset_left_m")),
        key=lambda r: r["frame"],
    )
    if not rows or [r["frame"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"Missing or repeated {camera} frame")
    gaps = np.diff([r["start_us"] for r in rows])
    if np.any(gaps <= 0):
        raise ValueError("Non-increasing video timestamps")
    # Encode a constant rate matching total elapsed time, retaining raw timing in replay.json.
    if fps is None:
        fps = float(1e6 / gaps.mean()) if len(gaps) else 10.0
    if not 0 < fps <= 240:
        raise ValueError("Video rate must be in (0, 240] Hz")
    writer = None
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    try:
        for row in rows:
            frame = cv.imread(str(Path(root) / row["path"]))
            if frame is None:
                raise ValueError(f"Unreadable PNG: {row['path']}")
            size = frame.shape[1], frame.shape[0]
            if writer is None:
                original = size
                if any(n % 2 for n in size):
                    raise ValueError("MP4 requires even frame dimensions")
                writer = cv.VideoWriter(str(dest), cv.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened():
                    raise RuntimeError("OpenCV MP4 encoder unavailable")
            if size != original:
                raise ValueError("Video dimensions changed")
            writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
    cap = cv.VideoCapture(str(dest))
    try:
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != original:
                raise ValueError("Decoded frame dimensions changed")
            decoded += 1
        rate = cap.get(cv.CAP_PROP_FPS)
        if decoded != len(rows) or abs(rate - fps) > 0.01:
            raise ValueError(f"MP4 verification failed: {decoded} frames at {rate} Hz")
    finally:
        cap.release()
    return {
        "camera": camera,
        "frames": decoded,
        "fps": rate,
        "duration_s": decoded / rate,
        "size": original,
        "path": str(dest),
    }
