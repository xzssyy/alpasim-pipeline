"""Run the inspection CLI on synthetic recordings using the shared YAML profile."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from tests.fixtures import CAMERAS, START_MS, TemporaryWorkspace, make_recording, write_json

REPO = Path(__file__).resolve().parents[1]
DRIVE = "lingxidrive"
PLANNER = "lingxiplanner"


class InspectTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def inspect(self, adapter, root, *args, expected=0):
        output = self.base / "reports" / adapter
        command = [
            sys.executable,
            "-B",
            "-m",
            "alpasim_pipeline",
            "inspect",
            "--dataset",
            adapter,
            "--root",
            str(root),
            "--output",
            str(output),
            *args,
        ]
        run = subprocess.run(
            command, check=False, cwd=REPO, text=True, capture_output=True, timeout=30
        )
        self.assertEqual(run.returncode, expected, run.stdout + run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        if expected == 2:
            return
        report = json.loads((output / "inspection.json").read_bytes())
        self.assertEqual(report["status"], "failed" if expected else "passed")
        self.assertIsInstance(report["errors"], list)
        self.assertIsInstance(report["warnings"], list)
        if expected:
            self.assertTrue(report["errors"])
            return
        self.assertEqual(report["errors"], [])
        return report, json.loads((output / "scene.json").read_bytes())

    def test_sensor_and_annotation_clocks(self):
        for adapter, cameras in [(DRIVE, CAMERAS[:4]), (PLANNER, CAMERAS)]:
            with self.subTest(adapter=adapter):
                root = make_recording(self.base / "captures", adapter)
                report, scene = self.inspect(adapter, root)
                self.assertEqual(report["camera_count"], len(cameras))
                self.assertEqual(report["frame_count"], 3)
                self.assertEqual(report["image_count"], 3 * len(cameras))
                self.assertEqual(report["od_boxes"], 3)
                self.assertEqual(report["od_tracks"], 1)
                self.assertTrue(scene["poses"])
                self.assertEqual([f["index"] for f in scene["frames"]], [0, 1, 2])
                for i, frame in enumerate(scene["frames"]):
                    ms = START_MS + i * 100
                    self.assertEqual(frame["timestamp_us"], ms * 1000)
                    self.assertEqual(
                        frame["od_timestamp_us"], (ms + (2 if adapter == DRIVE else 0)) * 1000
                    )
                    for _, logical, offset in cameras:
                        image = frame["images"][logical]
                        self.assertEqual(image["timestamp_us"], (ms + offset) * 1000)
                        self.assertFalse(Path(image["path"]).is_absolute())
                        self.assertTrue((root / image["path"]).is_file())

    def test_parent_and_exclusive_slice_preserve_source_index(self):
        for adapter in (DRIVE, PLANNER):
            with self.subTest(adapter=adapter):
                root = make_recording(self.base / "captures", adapter)
                report, scene = self.inspect(
                    adapter, root.parent, "--sequence", root.name, "--start", "1", "--stop", "2"
                )
                self.assertEqual(report["frame_count"], 1)
                self.assertEqual([f["index"] for f in scene["frames"]], [1])
                self.assertEqual(scene["frames"][0]["timestamp_us"], (START_MS + 100) * 1000)

    def test_missing_and_explicitly_empty_annotations_are_distinct(self):
        root = make_recording(self.base, DRIVE)
        od = root / "gt_info/Od"
        (od / "0000000000.json").unlink()
        write_json(od / "0000000001.json", {"annotations": [{"4D_Obj": []}]})
        report, scene = self.inspect(DRIVE, root)
        self.assertTrue(report["warnings"])
        self.assertEqual(report["od_boxes"], 1)
        self.assertIsNone(scene["frames"][0]["boxes"])
        self.assertEqual(scene["frames"][1]["boxes"], [])

    def test_missing_image(self):
        root = make_recording(self.base, DRIVE)
        (root / "Data/0000000001/camera_left.jpg").unlink()
        self.inspect(DRIVE, root, expected=1)

    def test_duplicate_sensor_timestamp(self):
        root = make_recording(self.base, DRIVE)
        path = root / "Data/0000000001/frame_meta.json"
        data = json.loads(path.read_bytes())
        data["sensor_timestamps"]["camera_front.jpg"] = START_MS + 2
        write_json(path, data)
        self.inspect(DRIVE, root, expected=1)

    def test_ambiguous_planner_image(self):
        root = make_recording(self.base, PLANNER)
        folder = root / "data" / str(START_MS)
        (folder / f"LeftMiddle_{START_MS + 1}.jpg").write_bytes(b"\xff\xd8duplicate\xff\xd9")
        self.inspect(PLANNER, root, expected=1)

    def test_malformed_calibration(self):
        root = make_recording(self.base, PLANNER)
        path = root / "calib.json"
        data = json.loads(path.read_bytes())
        data["camera"][0]["rotation_params"] = [1, 2]
        write_json(path, data)
        self.inspect(PLANNER, root, expected=1)

    def test_pose_coverage_includes_each_camera_timestamp(self):
        root = make_recording(self.base, PLANNER)
        path = root / "map/pose.json"
        # The last nominal frame is covered, but the front camera fires 2 ms later.
        write_json(path, json.loads(path.read_bytes())[:-1])
        self.inspect(PLANNER, root, expected=1)

    def test_missing_root(self):
        self.inspect(DRIVE, self.base / "unknown", expected=2)
