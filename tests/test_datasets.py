"""Cross-adapter acceptance tests using independent, short recordings."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

from alpasim_pipeline.cli import main
from alpasim_pipeline.config.data import load_config
from alpasim_pipeline.data import create_adapter
from alpasim_pipeline.data.inspection import summarize
from tests.fixtures import TemporaryWorkspace, make_recording, write_json

PROFILE = Path(__file__).resolve().parents[1] / "configs/config.yaml"


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryWorkspace()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.source = self.base / "recordings"
        self.drive = make_recording(self.source, "lingxidrive")
        self.planner = make_recording(self.source, "lingxiplanner")
        self.profile = PROFILE
        self.config = load_config(self.profile, dataset="lingxidrive", root=self.drive)
        self.metadata = self.drive / "Data/0000000000/frame_meta.json"

    def test_discovery_and_registry(self):
        for adapter, root in (("lingxidrive", self.drive), ("lingxiplanner", self.planner)):
            cfg = load_config(PROFILE, dataset=adapter, root=self.source)
            reader = create_adapter(cfg)
            self.assertEqual(reader.list_sequences(), [root.name])
            scene = reader.read_sequence(root.name)
            self.assertEqual(scene.sequence_id, root.name)
            self.assertEqual(len(scene.frames), 3)
            self.assertEqual(scene.diagnostics, [])
            summary = summarize(scene)
            self.assertEqual(summary["observations_outside_pose_range"], 0)
            self.assertEqual(summary["od_unaligned_frames"], 0)
            delta = 2000 if root == self.drive else 0
            self.assertEqual(summary["od_offset_from_frame_us"], [delta, delta])
            with self.assertRaises(ValueError):
                reader.read_sequence("../recordings")
        with self.assertRaisesRegex(ValueError, "Unknown adapter"):
            create_adapter(replace(self.config, adapter="unknown"))

    def test_drive_scene_aliases_are_exact_and_unambiguous(self):
        target = self.drive.rename(self.source / "0000540.clip")
        for root in (self.source, target):
            reader = create_adapter(replace(self.config, root=root))
            for name in ("0000540.clip", "0000540", "000540", "lingxi_0000540"):
                self.assertEqual(reader.resolve_scene(name), target.resolve())
        reader = create_adapter(replace(self.config, root=self.source))
        with self.assertRaisesRegex(ValueError, "not found"):
            reader.resolve_scene("0054")
        with self.assertRaises(ValueError):
            reader.sequence_path("000540")
        (self.source / "000540.clip" / "Data").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            reader.resolve_scene("000540")

    def test_planner_named_scene_under_platform_and_session(self):
        raw = "20260630085756.record.00233"
        folder = self.source / "PONY" / "2026-06-30_drive"
        folder.mkdir(parents=True)
        target = self.planner.rename(folder / raw)
        for root in (self.source, folder.parent, folder, target):
            reader = create_adapter(load_config(PROFILE, dataset="lingxiplanner", root=root))
            for name in (raw, raw + "_clip00", "lingxi_20260630085756_00233_clip00"):
                self.assertEqual(reader.resolve_scene(name), target.resolve())
            with self.assertRaisesRegex(ValueError, "Unsupported clip"):
                reader.resolve_scene(raw + "_clip01")
        (self.source / "WULING" / "another_session" / raw / "data").mkdir(parents=True)
        reader = create_adapter(load_config(PROFILE, dataset="lingxiplanner", root=self.source))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            reader.resolve_scene(raw + "_clip00")

    def test_scene_lookup_rejects_paths_patterns_and_symlink_escapes(self):
        cfg = replace(self.config, root=self.source)
        reader = create_adapter(cfg)
        self.assertEqual(reader.resolve_scene(self.drive.name), self.drive.resolve())
        for bad in ("", ".", "..", "../recordings", "/tmp", "a\\b", "*.clip", "syntheti?.clip"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                reader.resolve_scene(bad)
        outside = make_recording(self.base / "outside", "lingxidrive")
        (self.source / "linked.clip").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escapes"):
            reader.resolve_scene("linked.clip")

    def test_one_image_cannot_supply_two_views(self):
        data = json.loads(self.metadata.read_bytes())
        data["available_sensors"]["LeftMiddle"] = "camera_front.jpg"
        write_json(self.metadata, data)
        summary = summarize(create_adapter(self.config).read_sequence())
        self.assertEqual(summary["image_count"], 11)
        self.assertEqual(summary["errors"][0]["code"], "duplicate_image")
        self.assertEqual(summary["errors"][0]["camera"], "camera_left")

    def test_subset_keeps_front_od_clock_without_fabricating_times(self):
        cfg = replace(self.config, cameras=self.config.cameras[1:2])
        data = json.loads(self.metadata.read_bytes())
        del data["sensor_timestamps"]["camera_front.jpg"]
        write_json(self.metadata, data)
        scene = create_adapter(cfg).read_sequence()
        report = summarize(scene)
        self.assertEqual(report["image_count"], 3)
        self.assertEqual(report["od_unaligned_frames"], 1)
        self.assertIsNone(scene.frames[0].od_timestamp_us)
        self.assertEqual(report["warnings"][0]["code"], "od_time_unavailable")
        self.assertEqual(report["od_offset_from_frame_us"], [2000, 2000])

    def test_index_gap_preserves_source_key(self):
        (self.drive / "Data/0000000001").rename(self.base / "removed")
        scene = create_adapter(self.config).read_sequence()
        self.assertEqual([f.source_key for f in scene.frames], ["0000000000", "0000000002"])
        self.assertEqual(summarize(scene)["warnings"][0]["code"], "frame_index_gap")

    def test_ambiguous_numeric_keys_at_slice_boundary(self):
        (self.drive / "Data/1").mkdir()
        scene = create_adapter(replace(self.config, stop=2)).read_sequence()
        self.assertEqual(summarize(scene)["errors"][0]["code"], "duplicate_frame_key")

    def test_truncated_jpeg_and_portable_diagnostic(self):
        (self.metadata.parent / "camera_left.jpg").write_bytes(b"\xff\xd8truncated")
        first = summarize(create_adapter(self.config).read_sequence())
        self.assertEqual(first["errors"][0]["code"], "invalid_image")
        self.metadata.unlink()
        second = summarize(create_adapter(self.config).read_sequence())
        self.assertEqual(second["errors"][0]["code"], "invalid_frame_metadata")
        self.assertNotIn(str(self.source.resolve()), json.dumps(second))

    def test_output_is_fresh_and_outside_dataset(self):
        alias = self.base / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        output = self.base / "report"
        args = [
            "inspect",
            "--config",
            str(self.profile),
            "--dataset",
            "lingxidrive",
            "--root",
            str(self.source),
            "--sequence",
            self.drive.name,
            "--output",
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for dest in (self.drive / "new", self.source / "new", alias / "new"):
                self.assertEqual(main([*args, str(dest)]), 2)
                self.assertFalse(dest.exists())
            self.assertEqual(main([*args, str(output)]), 0)
            before = (output / "inspection.json").read_bytes()
            self.assertEqual(main([*args, str(output)]), 2)
            self.assertEqual((output / "inspection.json").read_bytes(), before)
