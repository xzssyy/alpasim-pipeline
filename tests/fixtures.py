"""Tiny, generated recordings for metadata inspection. No real sensor data."""

import errno
import json
import tempfile
import time
from pathlib import Path

START_MS = 1_700_000_000_000
# Intentionally asynchronous. Using the frame timestamp for every sensor must fail.
CAMERAS = (
    ("TrafficlightSlave4K", "camera_front", 2),
    ("LeftMiddle", "camera_left", -1),
    ("RightMiddle", "camera_right", 0),
    ("MiddleRear", "camera_rear", -3),
    ("LeftFront", "camera_front_left", 3),
    ("RightFront", "camera_front_right", -4),
)


class TemporaryWorkspace(tempfile.TemporaryDirectory):
    """Keep NAS cleanup retries local to temporary directories owned by tests."""

    def cleanup(self):
        # The NAS may briefly return ENOTEMPTY just after an unlink. Never
        # retry a test or suppress a persistent failure or a different error.
        for delay in (0.05, 0.2, 0.5):
            try:
                super().cleanup()
                return
            except OSError as error:
                if error.errno != errno.ENOTEMPTY:
                    raise
                time.sleep(delay)
        super().cleanup()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def make_recording(parent: Path, adapter: str) -> Path:
    planner = adapter == "lingxiplanner"
    root = parent / ("synthetic.record" if planner else "synthetic.clip")
    cameras = CAMERAS if planner else CAMERAS[:4]
    calibration = [
        {
            "pose_name": source,
            "intrinsics_params": [600, 0, 480, 0, 600, 270, 0, 0, 1],
            "rotation_params": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "translation_params": [0, 0, 1],
            "distortion_mode": 0,
            "distortion_params": [0] * 8,
        }
        for source, _, _ in cameras
    ]
    write_json(root / ("calib.json" if planner else "Map/calib.json"), {"camera": calibration})
    poses = [
        {
            "timestamp": (START_MS + 100 * i) / 1000,
            "pos": [0, i, 0],
            "quaternion": [0, 0, 0, 1],
        }
        for i in range(-1, 4)
    ]
    write_json(root / ("map/pose.json" if planner else "Map/pose.json"), poses)

    # Out-of-order creation catches accidental reliance on directory listing order.
    for i in (2, 0, 1):
        stamp = START_MS + 100 * i
        key = str(stamp) if planner else f"{i:010d}"
        folder = root / ("data" if planner else "Data") / key
        folder.mkdir(parents=True)
        images, times = {}, {}
        for source, logical, offset in cameras:
            name = f"{source}_{stamp + offset}.jpg" if planner else f"{logical}.jpg"
            # Inspection only needs file presence and JPEG markers, not image decoding.
            (folder / name).write_bytes(b"\xff\xd8synthetic\xff\xd9")
            images[source] = name
            times[name] = stamp + offset
        if not planner:
            write_json(
                folder / "frame_meta.json",
                {
                    "frame_id": i,
                    "timestamp": stamp,
                    "available_sensors": images,
                    "sensor_timestamps": times,
                },
            )
        od = root / ("gt_info/od/auto_label/latest" if planner else "gt_info/Od")
        box = {"trackId": 7, "label": "smallvehicle", "region": [0, 9 - i, 1, 4, 2, 2, 0]}
        write_json(od / f"{key}.json", {"annotations": [{"4D_Obj": [box]}, {}]})
    return root
