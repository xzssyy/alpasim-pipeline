"""Exercise the installer without downloading PyTorch or using a GPU."""

import hashlib
import io
import os
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from alpasim_pipeline.config import environment
from alpasim_pipeline.data.inputs import prepared, write_report
from tests.fixtures import TemporaryWorkspace
from tool import install_segmentation as installer


class SegmentationInstallTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryWorkspace())).resolve()
        self.deps = self.root / "external deps"
        self.site = self.root / "configs/config.yaml"
        self.site.parent.mkdir()
        self.original = environment.CONFIG_PATH.read_bytes()
        self.site.write_bytes(self.original)
        stack.enter_context(patch.dict(os.environ, {"DEPS": str(self.deps)}, clear=True))
        self.python = self.deps / "segmentation/bin/python"
        self.weights = self.deps / "models/segformer-b0"
        stack.enter_context(patch.object(environment, "CONFIG_PATH", self.site))
        stack.enter_context(patch.object(sys, "argv", ["install", "--deps", str(self.deps)]))
        stack.enter_context(
            patch.object(installer, "WEIGHTS_SHA256", hashlib.sha256(b"test").hexdigest())
        )
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.err = stack.enter_context(redirect_stderr(io.StringIO()))
        self.run_cmd = stack.enter_context(
            patch.object(installer.subprocess, "run", side_effect=self.fake_command)
        )
        self.worker = stack.enter_context(
            patch.object(installer, "launch", side_effect=self.fake_segment)
        )

    def fake_command(self, args, *, check):
        self.assertTrue(check)
        if args[:2] == ["uv", "venv"]:
            self.assertIn("3.12", args)
            self.assertIn("--relocatable", args)
            (args[-1] / "bin").mkdir(parents=True)
            (args[-1] / "bin/python").touch()
        elif args[:3] == ["uv", "pip", "install"]:
            self.assertTrue(args[4].is_file())
            self.assertEqual(args[-2:], ["-r", installer.ROOT / "requirements-segmentation.txt"])
        else:
            self.assertTrue(args[0].is_file())
            self.assertEqual(args[3], installer.MODEL)
            self.assertEqual(
                args[5:], ["config.json", "preprocessor_config.json", "pytorch_model.bin"]
            )
            args[4].mkdir()
            for name in args[5:]:
                (args[4] / name).write_bytes(b"test")

    def fake_segment(self, task, request, settings, scratch):
        self.assertEqual(task, "segment")
        self.assertEqual(request["device"], "cpu")
        self.assertTrue(Path(settings["segmentation_python"]).is_file())
        installer.check_weights(Path(request["weights"]))
        _, source = prepared(Path(request["manifest"]))
        out = Path(request["output"])
        out.mkdir()
        write_report(
            out / "inference.json",
            dict(source, device="cpu", model=installer.MODEL, classes=["road"] + ["other"] * 18),
        )

    def test_install_and_repeat_without_network(self):
        self.assertEqual(installer.main(), 0, self.err.getvalue())
        data = environment.load_environment(self.site)
        self.assertEqual(data["segmentation_python"], str(self.python))
        self.assertEqual(data["segmentation_weights"], str(self.weights))
        original = self.site.read_bytes()
        self.assertEqual(self.run_cmd.call_count, 3)
        self.run_cmd.reset_mock()
        self.assertEqual(installer.main(), 0, self.err.getvalue())
        self.run_cmd.assert_not_called()
        self.assertEqual(self.worker.call_count, 2)
        self.assertEqual(self.site.read_bytes(), original)

    def test_custom_interpreter_and_unset_weights(self):
        python = self.root / "shared python"
        python.touch()
        with patch.dict(os.environ, {"LINGXI_SEGMENTATION_PYTHON": str(python)}):
            self.assertEqual(installer.main(), 0, self.err.getvalue())
        self.run_cmd.assert_called_once()
        self.assertEqual(self.run_cmd.call_args.args[0][0], python)
        self.assertEqual(self.site.read_bytes(), self.original)

    def test_bad_existing_model_is_preserved(self):
        self.weights.mkdir(parents=True)
        for name in installer.FILES:
            (self.weights / name).write_bytes(b"bad")
        self.assertEqual(installer.main(), 1)
        self.assertIn("SHA-256", self.err.getvalue())
        self.assertEqual((self.weights / "pytorch_model.bin").read_bytes(), b"bad")
        self.assertEqual(self.site.read_bytes(), self.original)
        self.run_cmd.assert_not_called()
        self.worker.assert_not_called()

    def test_failed_probe_does_not_publish(self):
        self.worker.side_effect = RuntimeError("probe failed")
        self.assertEqual(installer.main(), 1)
        self.assertIn("probe failed", self.err.getvalue())
        self.assertFalse(self.python.parents[1].exists())
        self.assertFalse(self.weights.exists())
        self.assertEqual(self.site.read_bytes(), self.original)

    def test_existing_incomplete_environment_is_preserved(self):
        self.python.parent.mkdir(parents=True)
        self.assertEqual(installer.main(), 1)
        self.assertIn("segmentation_python", self.err.getvalue())
        self.assertTrue(self.python.parent.exists())
        self.run_cmd.assert_not_called()
        self.assertEqual(self.site.read_bytes(), self.original)
