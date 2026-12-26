"""Frame identity and exposure checks independent of pixel quality or a renderer."""

import unittest
from pathlib import Path

from tests.fixtures import TemporaryWorkspace, write_json
from tool.evaluate import pair_frames, sha256


class PairingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.manifest = root / "geometry/manifest.json"
        self.index = root / "render/replay.json"
        self.manifest.parent.mkdir()
        self.index.parent.mkdir()
        self.reference = self.manifest.parent / "front.jpg"
        self.render = self.index.parent / "front.png"
        self.reference.write_bytes(b"reference")
        self.render.write_bytes(b"prediction")
        self.row = {
            "name": "camera_front",
            "frame": 0,
            "source_frame": 39,
            "path": self.reference.name,
            "timestamp_us": 1024,
            "width": 40,
            "height": 32,
            "sha256": sha256(self.reference),
        }
        self.candidate = {
            "camera": "camera_front",
            "frame": 0,
            "source_frame": 39,
            "path": self.render.name,
            "start_us": 1023,
            "end_us": 1024,
        }
        self.save([self.row], [self.candidate])

    def save(self, references, predictions, *, sequence="sample"):
        write_json(self.manifest, {"sequence_id": "sample", "rows": references})
        write_json(self.index, {"sequence_id": sequence, "frames": predictions})

    def test_source_ordinal_and_both_exposure_edges(self):
        for first, last in [(1023, 1024), (1024, 1025)]:
            with self.subTest(first=first):
                self.save([self.row], [dict(self.candidate, start_us=first, end_us=last)])
                result = pair_frames(self.manifest, self.index.parent)
                self.assertEqual(result["errors"], [])
                self.assertEqual(result["expected"], 1)
                pair = result["pairs"][0]
                self.assertEqual((pair["frame"], pair["source_frame"]), (0, 39))
                self.assertEqual(pair["timestamp_us"], 1024)
                self.assertEqual(pair["source_sha256"], sha256(self.reference))

    def test_mismatches_and_missing_on_one_side(self):
        for changes, reason in [
            ({"source_frame": 40}, "source_frame_mismatch"),
            ({"start_us": 1025, "end_us": 1026}, "timestamp_mismatch"),
            ({"start_us": 1023, "end_us": 1025}, "timestamp_mismatch"),
            ({"start_us": 1024, "end_us": 1023}, "timestamp_mismatch"),
            ({"path": "gone.png"}, "missing_file"),
        ]:
            with self.subTest(changes=changes):
                self.save([self.row], [{**self.candidate, **changes}])
                result = pair_frames(self.manifest, self.index)
                self.assertEqual(result["pairs"], [])
                self.assertEqual([e["reason"] for e in result["errors"]], [reason])
        self.save([self.row], [dict(self.candidate, frame=1)])
        report = pair_frames(self.manifest, self.index)
        self.assertEqual(
            [e["reason"] for e in report["errors"]], ["missing_render", "unexpected_render"]
        )

    def test_reference_must_be_a_local_relative_jpeg(self):
        self.save([dict(self.row, path=str(self.reference))], [self.candidate])
        result = pair_frames(self.manifest, self.index)
        self.assertEqual(result["errors"][0]["reason"], "invalid_reference_path")
        self.save([self.row], [self.candidate])
        self.reference.unlink()
        self.assertEqual(
            pair_frames(self.manifest, self.index)["errors"][0]["reason"], "missing_file"
        )

    def test_duplicates_rejected_but_offset_views_separated(self):
        self.save([self.row], [self.candidate, self.candidate])
        result = pair_frames(self.manifest, self.index)
        self.assertEqual(result["pairs"], [])
        self.assertEqual(result["errors"][0]["reason"], "duplicate_render")
        self.save([self.row], [self.candidate, dict(self.candidate, offset_left_m=0.5)])
        result = pair_frames(self.manifest, self.index)
        self.assertEqual(len(result["pairs"]), 1)
        self.assertEqual(result["excluded"][0]["reason"], "offset_view")
        self.save([self.row, self.row], [self.candidate])
        with self.assertRaisesRegex(ValueError, "Duplicate reference"):
            pair_frames(self.manifest, self.index)

    def test_reject_unrelated_scene_or_render_outside_root(self):
        self.save([self.row], [self.candidate], sequence="other")
        with self.assertRaisesRegex(ValueError, "different sequence"):
            pair_frames(self.manifest, self.index)
        for name in ("../outside.png", "wrong.jpg"):
            with self.subTest(name=name):
                (self.index.parent / name).write_bytes(b"test")
                self.save([self.row], [dict(self.candidate, path=name)])
                result = pair_frames(self.manifest, self.index)
                self.assertEqual(result["errors"][0]["reason"], "invalid_render_path")

    def test_reject_offset_native_directory(self):
        self.index.unlink()
        write_json(
            self.index.parent / "rendered.json",
            {"request": {"args": ["--rig-translation-offset", "0", "1.2", "0"]}},
        )
        with self.assertRaisesRegex(ValueError, "Offset"):
            pair_frames(self.manifest, self.index.parent)
