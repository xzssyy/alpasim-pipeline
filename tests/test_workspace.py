"""Regression checks for transient NAS failures during fixture cleanup."""

import errno
import tempfile
import unittest
from unittest.mock import patch

from tests.fixtures import TemporaryWorkspace


class CleanupTests(unittest.TestCase):
    def test_transient_not_empty(self):
        workspace = TemporaryWorkspace()
        self.addCleanup(workspace.cleanup)
        with (
            patch("tests.fixtures.time.sleep") as wait,
            patch.object(
                tempfile.TemporaryDirectory,
                "cleanup",
                side_effect=[OSError(errno.ENOTEMPTY, "busy"), None],
            ) as cleanup,
        ):
            workspace.cleanup()
        self.assertEqual(cleanup.call_count, 2)
        wait.assert_called_once()

    def test_other_and_persistent_errors_propagate(self):
        for code, attempts in ((errno.EACCES, 1), (errno.ENOTEMPTY, 4)):
            with self.subTest(code=code):
                workspace = TemporaryWorkspace()
                self.addCleanup(workspace.cleanup)
                with (
                    patch("tests.fixtures.time.sleep"),
                    patch.object(
                        tempfile.TemporaryDirectory, "cleanup", side_effect=OSError(code, "failed")
                    ) as cleanup,
                    self.assertRaises(OSError) as error,
                ):
                    workspace.cleanup()
                self.assertEqual(error.exception.errno, code)
                self.assertEqual(cleanup.call_count, attempts)
