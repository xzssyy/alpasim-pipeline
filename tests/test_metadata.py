"""Validate mixed scene metadata independently of training and vendor runtimes."""

import json
import unittest
from pathlib import Path

from alpasim_pipeline.data import load_adapters, load_metadata
from tests.fixtures import TemporaryWorkspace, make_recording, write_json

REPO = Path(__file__).resolve().parents[1]


class MetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryWorkspace()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.path = self.base / "configs" / "scenes.json"
        self.path.parent.mkdir()
        self.drive = {"dataset": "lingxidrive", "path": "../drive", "scene": "000540"}

    def test_metadata_needs_no_recordings(self):
        rows = [self.drive, {"dataset": "lingxiplanner", "path": "../planner/synthetic.record"}]
        write_json(self.path, rows)
        self.assertEqual(load_metadata(self.path), rows)

    def test_public_example_and_schema_use_the_registered_datasets(self):
        rows = load_metadata(REPO / "examples/scenes.json")
        schema = json.loads((REPO / "docs/scenes.schema.json").read_bytes())
        fields = schema["items"]["properties"]
        mixed = load_metadata(REPO / "tests/data/mixed-scenes.json")
        self.assertEqual(set(fields["dataset"]["enum"]), {row["dataset"] for row in mixed})
        self.assertTrue({row["dataset"] for row in rows} <= set(fields["dataset"]["enum"]))
        self.assertEqual(set(schema["items"]["required"]), {"dataset", "path"})
        for row in rows:
            self.assertFalse(row.keys() - fields.keys())

    def test_malformed_json_and_duplicate_keys(self):
        for text in ('[{"dataset":', '[{"dataset":"lingxidrive","path":"a","path":"b"}]'):
            self.path.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_metadata(self.path)

    def test_invalid_schema(self):
        cases = [[], {}, self.drive, [None], [{"dataset": "lingxidrive"}], [{"path": "a"}]]
        fields = {
            "dataset": ("unknown", "LingxiDrive", 1),
            "path": (None, 1, "", " "),
            "scene": (None, 540, "", " a", "a ", ".", "..", "../a", "a/b", "a\\b", "*.clip", "a?"),
            "start": (-1, True, 0.5, "2"),
            "stop": (-1, 0, True, 1.5, "3"),
            "iterations": (10000,),
        }
        for key, values in fields.items():
            cases.extend([{**self.drive, key: value}] for value in values)
        cases.extend([{**self.drive, "start": 2, "stop": stop}] for stop in (1, 2))
        for data in cases:
            write_json(self.path, data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                load_metadata(self.path)

    def test_mixed_sources_and_ranges_preserve_request_order(self):
        drive = self.base / "drive"
        for name in ("0000540.clip", "0000541.clip"):
            make_recording(drive, "lingxidrive").rename(drive / name)
        session = self.base / "planner" / "PONY" / "2026-06-30_trip"
        raw = "20260630085756.record.00233"
        planner = make_recording(session, "lingxiplanner").rename(session / raw)
        rows = [
            {**self.drive, "start": 1, "stop": 3},
            {"dataset": "lingxiplanner", "path": str(planner)},
            {"dataset": "lingxidrive", "path": "../drive/0000541.clip"},
        ]
        write_json(self.path, rows)
        readers = load_adapters(self.path)
        self.assertEqual(
            list(readers),
            [("lingxidrive", "000540"), ("lingxiplanner", raw), ("lingxidrive", "0000541.clip")],
        )
        paths = [drive / "0000540.clip", planner, drive / "0000541.clip"]
        for ((dataset, _), reader), path in zip(readers.items(), paths):
            self.assertEqual(reader.sequence_path(), path.resolve())
            scene = reader.read_sequence()
            self.assertEqual((scene.adapter, scene.sequence_id), (dataset, path.name))
            indices = [1, 2] if path == paths[0] else [0, 1, 2]
            self.assertEqual([f.index for f in scene.frames], indices)
            self.assertEqual(scene.diagnostics, [])

    def test_duplicate_recording_missing_scene_or_unselected_parent(self):
        drive = self.base / "drive"
        make_recording(drive, "lingxidrive").rename(drive / "0000540.clip")
        for extra in (
            {**self.drive, "scene": "0000540.clip", "start": 1},
            {"dataset": "lingxidrive", "path": "../drive/0000540.clip"},
            {**self.drive, "scene": "0000541.clip"},
            {**self.drive, "path": "../missing"},
            {"dataset": "lingxidrive", "path": "../drive"},
        ):
            write_json(self.path, [self.drive, extra])
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                load_adapters(self.path)

    def test_profile_adapter_mismatch(self):
        root = make_recording(self.base, "lingxiplanner")
        write_json(self.path, [{"dataset": "lingxidrive", "path": str(root)}])
        target = self.base / "lingxidrive.yaml"
        target.write_text(
            "adapter: lingxiplanner\ncameras: [{source: a, name: b, width: 10, height: 12}]\n"
        )
        with self.assertRaises(ValueError):
            load_adapters(self.path, config_dir=self.base)
