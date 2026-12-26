"""Verify the public profile, installer handoff and non-executable path substitutions."""

import io
import os
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from alpasim_pipeline.config import environment, expand_path
from alpasim_pipeline.config.data import load_config
from alpasim_pipeline.data import load_adapters, select_recording
from tests.fixtures import TemporaryWorkspace, make_recording
from tool import install_alpasim, install_nurec


class SiteConfigTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryWorkspace())).resolve()
        self.deps = self.root / "deps #1"
        self.site = self.root / "config.yaml"
        self.original = environment.CONFIG_PATH.read_bytes()
        self.site.write_bytes(self.original)
        stack.enter_context(patch.object(environment, "CONFIG_PATH", self.site))
        stack.enter_context(patch.dict(os.environ, {"DEPS": str(self.deps)}, clear=True))
        stack.enter_context(patch.object(sys, "argv", ["install", "--deps", str(self.deps)]))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def test_installers_preserve_variable_references(self):
        alpa = self.deps / "alpasim"
        python = self.deps / "envs/alpasim/bin/python"
        nurec = self.deps / "nurec/26.10.00"
        with (
            patch.object(install_alpasim, "install", return_value=(alpa, python)),
            patch.object(install_nurec, "install", return_value=nurec),
        ):
            for script in (install_alpasim, install_nurec, install_alpasim):
                self.assertEqual(script.main(), 0)
        data = environment.load_environment(self.site)
        self.assertEqual(data["alpasim_root"], str(alpa))
        self.assertEqual(data["alpasim_python"], str(python))
        self.assertEqual(data["nurec_root"], str(nurec))
        self.assertEqual(data["cache"], str(self.deps / "cache/nurec"))
        self.assertNotIn("env_script", data)
        self.assertEqual(self.site.read_bytes(), self.original)

    def test_overrides_and_missing_values(self):
        with patch.dict(os.environ, {"LINGXI_ALPASIM_ROOT": "/external/alpasim"}, clear=True):
            data = environment.load_environment(self.site, fields={"alpasim_root"})
            self.assertEqual(data["alpasim_root"], "/external/alpasim")
            with self.assertRaisesRegex(ValueError, "DEPS"):
                environment.load_environment(self.site)
        self.assertEqual(expand_path("${VALUE}", "root", {"VALUE": "a $x"}), "a $x")
        for value in ("$(echo x)", "${MISSING}", "${DEPS:-$(echo x)}"):
            with self.assertRaises(ValueError):
                expand_path(value, "root", {})

    def test_all_scenes_share_dataset_roots(self):
        drive, planner = self.root / "drive", self.root / "planner"
        for key, root, names in [
            ("lingxidrive", drive, ("0000540.clip", "0000541.clip")),
            (
                "lingxiplanner",
                planner,
                ("20260630085756.record.00233", "20260630085756.record.00235"),
            ),
        ]:
            for name in names:
                make_recording(root, key).rename(root / name)
        with patch.dict(
            os.environ, {"LINGXIDRIVE_ROOT": str(drive), "LINGXIPLANNER_ROOT": str(planner)}
        ):
            manifest = Path(__file__).resolve().parents[1] / "tests/data/mixed-scenes.json"
            rows = load_adapters(manifest, config=self.site)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows["lingxidrive", "0000541.clip"].config.stop, 20)
            self.assertEqual(
                select_recording(manifest, self.site, sequence="0000541.clip").stop, 20
            )
            with self.assertRaisesRegex(ValueError, "Matched 4"):
                select_recording(manifest, self.site)
        with patch.dict(os.environ, {"LINGXIDRIVE_ROOT": str(drive)}, clear=True):
            self.assertEqual(
                select_recording(manifest, self.site, sequence="0000540.clip").root,
                drive / "0000540.clip",
            )

    def test_fixed_adapter(self):
        self.site.write_text(
            self.original.decode().replace("adapter: auto", "adapter: lingxiplanner")
        )
        self.assertEqual(load_config(self.site, root=self.root).adapter, "lingxiplanner")
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_config(self.site, dataset="lingxidrive", root=self.root)

    def test_errors_preserve_config(self):
        for raw in (
            "gpu: -1",
            "gpu: 0\ngpu: 2",
            "unknown: 1",
            "gpu: [",
            "environment: {}\ntrainig: {}",
        ):
            self.site.write_text(raw)
            with self.assertRaises(ValueError):
                environment.load_environment(self.site)
            self.assertEqual(self.site.read_text(), raw)
