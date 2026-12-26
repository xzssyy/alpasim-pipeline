"""Exercise installation, reuse and failure handling without network access."""

import io
import subprocess
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tests.fixtures import TemporaryWorkspace
from tool import install_alpasim as installer


class AlpaSimInstallTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.base = Path(stack.enter_context(TemporaryWorkspace())).resolve() / "test deps"
        self.source = self.base / "alpasim"
        self.python = self.base / "envs/alpasim/bin/python"
        stack.enter_context(patch.object(installer.shutil, "which", return_value="/bin/tool"))
        self.head = stack.enter_context(
            patch.object(subprocess, "check_output", return_value=installer.TESTED_COMMIT)
        )
        self.run = stack.enter_context(patch.object(subprocess, "run", side_effect=self.command))
        self.check = stack.enter_context(patch.object(installer, "check_alpasim"))

    def command(self, cmd, **kwargs):
        if cmd[:2] == ["git", "clone"]:
            (cmd[-1] / ".git").mkdir(parents=True)
        elif cmd[:2] == ["uv", "venv"]:
            (cmd[-1] / "bin").mkdir(parents=True)
            (cmd[-1] / "bin/python").touch()
        else:
            self.assertEqual(cmd[:3], ["uv", "pip", "install"])

    def test_fresh_install_and_reuse(self):
        self.assertEqual(installer.install(self.base), (self.source, self.python))
        self.assertTrue(self.python.is_file())
        build = self.run.call_args_list[-2].args[0]
        self.assertIn(self.source / "src/grpc", build)
        self.assertIn(self.source / "src/utils_rs", build)
        self.assertNotIn(self.source / "src/driver", build)
        self.run.reset_mock()
        installer.install(self.base)
        self.run.assert_not_called()
        self.assertEqual(self.check.call_args.args[0]["alpasim_python"], str(self.python))

    def test_default_installs_entry_points_without_unrelated_models(self):
        installer.install(self.base)
        runtime, driver = [c.args[0] for c in self.run.call_args_list[-2:]]
        for name in ("runtime", "plugins", "controller", "eval"):
            self.assertIn(self.source / "src" / name, runtime)
        self.assertIn(installer.TRAJDATA, runtime)
        self.assertIn("--no-deps", driver)
        self.assertIn(self.source / "src/driver", driver)
        self.run.reset_mock()
        self.check.side_effect = ValueError("Missing Driver")
        with self.assertRaisesRegex(ValueError, "Missing Driver"):
            installer.install(self.base)
        self.run.assert_not_called()

    def test_legacy_closed_loop_option_uses_the_same_install(self):
        with (
            patch("sys.argv", ["install_alpasim.py", "--deps", str(self.base), "--closed-loop"]),
            patch.object(installer, "report_install"),
        ):
            self.assertEqual(installer.main(), 0)
        self.assertIn(self.source / "src/driver", self.run.call_args.args[0])

    def test_existing_different_revision_is_not_modified(self):
        (self.source / ".git").mkdir(parents=True)
        self.head.return_value = "1" * 40
        with self.assertRaisesRegex(ValueError, "revision"):
            installer.install(self.base)
        self.run.assert_not_called()
        self.assertTrue((self.source / ".git").is_dir())

    def test_unexpected_download_is_not_published(self):
        self.head.return_value = "2" * 40
        with self.assertRaises(ValueError):
            installer.install(self.base)
        self.assertFalse(self.source.exists())
        self.check.assert_not_called()

    def test_probe_failure_keeps_source_for_retry(self):
        self.check.side_effect = ValueError("reader unavailable")
        with self.assertRaisesRegex(ValueError, "reader unavailable"):
            installer.install(self.base)
        self.assertTrue((self.source / ".git").is_dir())
        self.assertFalse((self.base / "envs/alpasim").exists())

    def test_incomplete_existing_environment_is_preserved(self):
        (self.source / ".git").mkdir(parents=True)
        marker = self.base / "envs/alpasim/user-file"
        marker.parent.mkdir(parents=True)
        marker.write_text("keep")
        with self.assertRaisesRegex(ValueError, "Incomplete environment"):
            installer.install(self.base)
        self.assertEqual(marker.read_text(), "keep")
        self.run.assert_not_called()

    def test_missing_tool_stops_before_checkout(self):
        with (
            patch.object(installer.shutil, "which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "cargo"),
        ):
            installer.install(self.base)
        self.run.assert_not_called()
        self.assertFalse(self.base.exists())
