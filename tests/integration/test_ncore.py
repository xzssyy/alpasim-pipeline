"""Run preflight on a CPU and optional roundtrip in an NCore V4 environment."""

import gc
import json
import unittest
from importlib.util import find_spec
from pathlib import Path

from tests.fixtures import TemporaryWorkspace
from tests.test_geometry import HAS_GEOMETRY, make_scene

if HAS_GEOMETRY:
    from alpasim_pipeline.data.ncore import (
        annotation_records,
        prepare,
        verify_sequence,
        write_sequence,
    )
    from alpasim_pipeline.data.rectify import prepare_scene


@unittest.skipUnless(HAS_GEOMETRY, "Install geometry dependencies")
class NCoreTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryWorkspace()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.scene, self.root = make_scene(self.base)
        prepare_scene(self.scene, self.root, self.base / "geometry")
        self.manifest = self.base / "geometry" / "manifest.json"
        self.data = json.loads(self.manifest.read_bytes())

    def test_independent_pose_clocks(self):
        groups, poses, extrinsics = prepare(self.manifest)
        self.assertEqual(list(groups), ["camera_front", "camera_left"])
        self.assertEqual(len(extrinsics), 2)
        self.assertEqual(len(poses), 6)
        self.assertTrue(Path(groups["camera_front"][0]["path"]).is_file())
        scene, root = make_scene(self.base, "lingxidrive")
        prepare_scene(scene, root, self.base / "drive")
        _, poses, _ = prepare(self.base / "drive" / "manifest.json")
        self.assertEqual(len(poses), 4)

    def test_two_wheeler_track_labels(self):
        frames = self.data["frames"]
        for label, expected in (
            ("bicycle", "bicycle"),
            ("cyclist", "cyclist"),
            ("emotorbicyclist", "motorcycle_with_rider"),
        ):
            for frame in frames:
                frame["boxes"][0]["label"] = label
            records, issues = annotation_records(frames)
            self.assertEqual(issues, [])
            self.assertEqual([row[1] for row in records], [expected, expected])

    def test_duplicates_and_unknown_labels(self):
        frames = self.data["frames"]
        records, issues = annotation_records(frames)
        self.assertEqual(len(records), 2)
        self.assertEqual(issues, [])
        box = frames[0]["boxes"][0]
        frames[0]["boxes"].append(box)
        with self.assertRaisesRegex(ValueError, "Duplicate track"):
            annotation_records(frames)
        frames[0]["boxes"] = [{**box, "label": "unknown"}]
        frames[1]["boxes"] = None
        records, issues = annotation_records(frames)
        self.assertEqual(records, [])
        self.assertIn("Unmapped", " ".join(issues))
        self.assertIn("no aligned", " ".join(issues))
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "complete OD"):
            write_sequence(self.manifest, self.base / "ncore", require_dynamic=True)

    def test_single_observation_is_preserved_but_cannot_be_interpolated(self):
        frames = self.data["frames"]
        frames[1]["boxes"] = []
        records, issues = annotation_records(frames)
        self.assertEqual(len(records), 1)
        self.assertIn("two timestamps", " ".join(issues))

    def test_corrupt_image_and_reordered_manifest(self):
        row = self.data["rows"][0]
        (self.manifest.parent / row["path"]).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare(self.manifest)
        self.data["rows"].reverse()
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "order"):
            prepare(self.manifest)

    @unittest.skipUnless(find_spec("ncore"), "Requires the NuRec NCore V4 runtime")
    def test_vendor_roundtrip(self):
        # NCore readers keep cyclic references to the ITAR file. Release them
        # before TemporaryDirectory unlinks the archive on a network share.
        self.addCleanup(gc.collect)
        boxes = self.data["frames"][0]["boxes"]
        boxes.append({**boxes[0], "track_id": "75", "label": "middlebus"})
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")
        output = self.base / "ncore"
        result = write_sequence(self.manifest, output, require_dynamic=True)
        self.assertTrue(result["verified"])
        self.assertEqual(result["rig_pose_samples"], 6)
        self.assertEqual(result["od_tracks"], 2)
        self.assertEqual(result["od_boxes"], 3)
        self.assertEqual(result["od_single_observation_tracks"], ["od_75"])
        for camera in result["cameras"].values():
            self.assertEqual(camera["decoded_and_matched_jpegs"], 2)
            self.assertEqual(camera["principal_px"], [32, 24])
        self.assertTrue(verify_sequence(self.manifest, output)["verified"])
        self.assertTrue((output / "verification.json").is_file())
        with self.assertRaises(FileExistsError):
            write_sequence(self.manifest, output)
