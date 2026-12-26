"""Synthetic records covering common input fields, with no vendor imports."""

import json
import unittest
from pathlib import Path

from alpasim_pipeline.data.fields import read_boxes, read_calibrations, read_poses
from tests.fixtures import TemporaryWorkspace

CAMERA = {
    "pose_name": "front_view",
    "intrinsics_params": [500, 0, 200, 0, 490, 180, 0, 0, 1],
    "rotation_params": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    "translation_params": [2, 4, 1],
    "distortion_mode": 0,
    "distortion_params": [0] * 8,
}
POSE = {"timestamp": 5.0, "pos": [1, 2, 3], "quaternion": [0, 0, 0, 1]}
BOX = {"trackId": 3, "label": "new_category", "region": [-2, 1, 0, 3, 2, 1, -0.5]}


class TestFields(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryWorkspace()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data.json"
        self.issues = []

    def save(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_calibrations_preserve_raw_parameters(self):
        self.save(
            {
                "camera": [
                    CAMERA,
                    dict(CAMERA, pose_name="side", distortion_mode=1, distortion_params=[0.2] * 4),
                ]
            }
        )
        data = read_calibrations(self.path, ["front_view", "side"], self.issues)
        self.assertEqual(self.issues, [])
        self.assertEqual(data["front_view"].intrinsics, tuple(CAMERA["intrinsics_params"]))
        self.assertEqual(data["side"].distortion, (0.2,) * 4)

    def test_missing_and_ambiguous_camera(self):
        self.save({"camera": [CAMERA, CAMERA]})
        data = read_calibrations(self.path, ["front_view", "absent"], self.issues)
        self.assertEqual(data, {})
        self.assertEqual(
            [(x.code, x.camera) for x in self.issues],
            [("invalid_calibration", "front_view"), ("missing_calibration", "absent")],
        )

    def test_invalid_camera_parameters(self):
        for values in [
            {"intrinsics_params": [0] * 9},
            {"rotation_params": [1, 0, 0, 0, 1, 0, 0, 0, -1]},
            {"rotation_params": [2, 0, 0, 0, 1, 0, 0, 0, 1]},
            {"translation_params": [1, None, 2]},
            {"distortion_mode": True},
            {"distortion_params": [0, 0]},
        ]:
            with self.subTest(values=values):
                self.issues.clear()
                self.save({"camera": [dict(CAMERA, **values)]})
                self.assertEqual(read_calibrations(self.path, ["front_view"], self.issues), {})
                self.assertEqual(self.issues[0].code, "invalid_calibration")

    def test_sorted_poses_and_collisions_after_rounding(self):
        self.save([POSE, dict(POSE, timestamp=1.123456), dict(POSE, timestamp=5.0000001)])
        poses = read_poses(self.path, self.issues)
        self.assertEqual([p.timestamp_us for p in poses], [1123456, 5000000])
        self.assertEqual(poses[0].quaternion_xyzw, (0, 0, 0, 1))
        self.assertEqual(self.issues[0].code, "duplicate_pose_timestamp")

    def test_invalid_poses(self):
        self.save(
            [
                dict(POSE, timestamp=True),
                dict(POSE, pos=[1, 2, float("nan")]),
                dict(POSE, quaternion=[0] * 4),
            ]
        )
        self.assertEqual(read_poses(self.path, self.issues), [])
        self.assertEqual([x.code for x in self.issues], ["invalid_pose"] * 3)

    def test_optional_od_states(self):
        self.assertIsNone(read_boxes(self.path, 7, self.issues))
        self.assertEqual(self.issues[0].level, "warning")
        self.assertEqual(self.issues[0].code, "missing_od")
        self.save({"annotations": [{"4D_Obj": []}, {}]})
        self.assertEqual(read_boxes(self.path, 8, self.issues), [])
        self.assertEqual(len(self.issues), 1)
        self.save({"annotations": [{"4D_Obj": [BOX]}, {}]})
        boxes = read_boxes(self.path, 9, self.issues)
        self.assertEqual(boxes[0].region, tuple(BOX["region"]))
        self.assertEqual(boxes[0].track_id, "3")
        self.assertEqual(boxes[0].label, "new_category")

    def test_invalid_od_is_never_an_observed_empty_frame(self):
        for data in [
            None,
            {"annotations": []},
            {"annotations": [{}]},
            {"annotations": [{"4D_Obj": [BOX, dict(BOX, trackId="3")]}]},
            {"annotations": [{"4D_Obj": [dict(BOX, region=[0] * 7)]}]},
            {"annotations": [{"4D_Obj": [dict(BOX, trackId=False)]}]},
        ]:
            with self.subTest(data=data):
                self.issues.clear()
                self.save(data)
                self.assertIsNone(read_boxes(self.path, 4, self.issues))
                (issue,) = self.issues
                self.assertEqual((issue.code, issue.level, issue.frame), ("invalid_od", "error", 4))

    def test_missing_files_and_corrupt_json(self):
        self.assertEqual(read_calibrations(self.path, ["front_view"], self.issues), {})
        self.assertEqual(read_poses(self.path, self.issues), [])
        self.path.write_bytes(b"invalid")
        self.assertIsNone(read_boxes(self.path, 2, self.issues))
        self.assertEqual(
            [x.code for x in self.issues], ["missing_calibration", "missing_poses", "invalid_od"]
        )
        self.assertNotIn(str(self.path.parent), str(self.issues))
