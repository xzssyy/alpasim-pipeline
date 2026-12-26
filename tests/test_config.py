"""Dataset profiles must be portable, explicit and safe to override."""

import unittest
from pathlib import Path

import yaml

from alpasim_pipeline.config.data import CameraConfig, load_config
from tests.fixtures import TemporaryWorkspace

PROFILE = Path(__file__).resolve().parents[1] / "configs/config.yaml"


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "scene.yaml"
        self.camera = {
            "source": "Image_01",
            "name": "camera_front",
            "width": 640,
            "height": 360,
        }
        self.base = {
            "adapter": "new_format",
            "root": "records",
            "cameras": [self.camera],
        }

    def write(self, **settings):
        self.path.write_text(yaml.safe_dump({**self.base, **settings}), encoding="utf-8")

    def test_sample_profiles(self):
        for adapter, count in [("lingxidrive", 4), ("lingxiplanner", 6)]:
            with self.subTest(adapter=adapter):
                with self.assertRaisesRegex(ValueError, "--root"):
                    load_config(PROFILE, dataset=adapter)
                cfg = load_config(PROFILE, dataset=adapter, root=self.path.parent)
                self.assertEqual(cfg.adapter, adapter)
                self.assertEqual((cfg.start, cfg.stop, cfg.sequence), (0, None, None))
                self.assertEqual(len(cfg.cameras), count)
                self.assertEqual(
                    cfg.cameras[0],
                    CameraConfig("TrafficlightSlave4K", "camera_front", 960, 540),
                )
                self.assertTrue(all((c.width, c.height) == (960, 768) for c in cfg.cameras[1:]))

    def test_relative_roots_and_overrides(self):
        self.write(sequence="log-a", start=10, stop=20)
        cfg = load_config(self.path)
        self.assertEqual(cfg.root, (self.path.parent / "records").resolve())
        self.assertEqual((cfg.sequence, cfg.start, cfg.stop), ("log-a", 10, 20))
        cfg = load_config(self.path, root="records", sequence="log-b", start=0, stop=3)
        self.assertEqual(cfg.root, (Path.cwd() / "records").resolve())
        self.assertEqual((cfg.sequence, cfg.start, cfg.stop), ("log-b", 0, 3))
        self.assertEqual(cfg.cameras, (CameraConfig(**self.camera),))

    def test_invalid_profiles(self):
        for settings in (
            {"adapter": None},
            {"adaptor": "unsupported"},
            {"cameras": []},
            {"cameras": [None]},
            {"cameras": [{**self.camera, "width": 0}]},
            {"cameras": [{**self.camera, "height": True}]},
            {"cameras": [{**self.camera, "extra": 1}]},
            {"cameras": [{**self.camera, "name": "bad/name"}]},
            {"start": -1},
            {"start": False},
            {"start": 0.5},
            {"start": 3, "stop": 3},
            {"stop": "10"},
            {"root": False},
            {"root": ""},
        ):
            with self.subTest(settings=settings):
                self.write(**settings)
                with self.assertRaisesRegex(ValueError, "scene.yaml"):
                    load_config(self.path)

    def test_invalid_cli_selection(self):
        self.write(start=3)
        with self.assertRaisesRegex(ValueError, "stop"):
            load_config(self.path, stop=2)
        for value in ("", "..", ".", "a/b", "/abs", "D:other", r"a\b", "a\x00b", 3):
            with (
                self.subTest(sequence=value),
                self.assertRaisesRegex(ValueError, "sequence"),
            ):
                load_config(self.path, sequence=value)

    def test_camera_aliases_are_one_to_one(self):
        for different, duplicate in (("source", "name"), ("name", "source")):
            self.write(cameras=[self.camera, {**self.camera, different: "other"}])
            with self.assertRaisesRegex(ValueError, f"duplicate camera {duplicate}"):
                load_config(self.path)

    def test_reject_duplicate_keys_and_unsafe_tags(self):
        for content, reason in (
            ("root: a\nroot: b", "duplicate key"),
            ("cameras: [{width: 12, width: 14}]", "duplicate key"),
            ("adapter: !!python/tuple [1,2]", "constructor"),
            ("null", "mapping"),
        ):
            self.path.write_text(content, encoding="utf-8")
            with (
                self.subTest(content=content),
                self.assertRaisesRegex(ValueError, reason),
            ):
                load_config(self.path)
