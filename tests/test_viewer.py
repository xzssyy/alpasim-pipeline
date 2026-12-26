"""Test the AlpaSim-to-NuRec viewer handoff without CUDA or a browser."""

import io
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from alpasim_pipeline.cli import main
from alpasim_pipeline.simulation.viewer import _run_viewer
from tests.fixtures import TemporaryWorkspace


class ViewerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryWorkspace())).resolve()
        self.scene = root / "exported scene.usdz"
        self.scene.write_bytes(b"stub")
        self.config = root / "config.yaml"
        self.config.write_text(
            "adapter: auto\ntraining: {}\nenvironment:\n  gpu: 1\n  nurec_root: ./nurec\n"
        )
        self.args = ["viewer", "--usdz", str(self.scene), "--config", str(self.config)]
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(self.output))
        self.probe = stack.enter_context(patch("socket.socket")).return_value.__enter__.return_value
        self.reader = stack.enter_context(patch("alpasim_pipeline.simulation.reader.verify"))
        self.reader.return_value = {
            "scene_id": "example",
            "frame_counts": {"camera_front": 80},
            "traffic_objects": 139,
        }
        self.launch = stack.enter_context(
            patch("alpasim_pipeline.environment.nurec_runtime.run_nurec")
        )

    def test_verified_scene_uses_the_local_gpu_viewer(self):
        self.assertEqual(main(self.args + ["--port", "9020"]), 0)
        self.probe.bind.assert_called_once_with(("127.0.0.1", 9020))
        self.assertEqual(self.reader.call_args.args[0], self.scene)
        script, options, env, work = self.launch.call_args.args
        self.assertEqual(script.name, "viewer.py")
        self.assertEqual(options, ["--artifact-path", str(self.scene), "--port", "9020"])
        self.assertEqual(env["gpu"], 1)
        self.assertEqual(self.launch.call_args.kwargs, {"gpu": True, "interactive": True})
        self.assertIn("example", self.output.getvalue())
        self.assertFalse(work.exists())

    def test_full_resolution_before_start_with_or_without_overlays(self):
        for full in (False, True):
            with self.subTest(full_overlays=full):
                extra = ["--full-overlays"] if full else []
                self.assertEqual(main(self.args + extra), 0)
                options = self.launch.call_args.args[1]
                vendor = Mock()
                viewer = vendor.USDZViewer.return_value
                step = viewer.config.ray_subsampling_step
                step.high_resolution, step.low_resolution = 4.0, 16.0

                def check_resolution(step=step):
                    self.assertEqual((step.high_resolution, step.low_resolution), (1.0, 2.0))

                viewer.start_server.side_effect = check_resolution

                class Render:
                    def _add_gaussian_centers_point_cloud(self):
                        return "overlay"

                    def _update_ego(self):
                        return "ego"

                with patch.dict(
                    "sys.modules",
                    {
                        "apps.viewer.abstract_viewer": Mock(RenderStateMachine=Render),
                        "apps.viewer.usdz_viewer": vendor,
                    },
                ):
                    _run_viewer(options.copy())
                self.assertEqual(Render()._update_ego(), "ego" if full else None)
                vendor.Artifact.assert_called_once_with(source=self.scene)
                vendor.USDZViewer.assert_called_once_with(
                    vendor.Artifact.return_value, host="127.0.0.1", port=8080
                )
                viewer.start_server.assert_called_once_with()
                self.assertEqual(
                    Render()._add_gaussian_centers_point_cloud(), "overlay" if full else None
                )

    def test_reject_bad_port_or_scene_before_loading(self):
        for port in ["0", "65536"]:
            self.assertEqual(main(self.args + ["--port", port]), 2)
        self.probe.bind.side_effect = OSError("occupied")
        self.assertEqual(main(self.args), 2)
        self.assertIn("occupied", self.output.getvalue())
        self.scene.write_bytes(b"")
        self.assertEqual(main(self.args), 2)
        self.reader.assert_not_called()
        self.launch.assert_not_called()

    def test_no_viewer_if_alpasim_rejects_scene(self):
        self.reader.side_effect = ValueError("reader rejected scene")
        self.assertEqual(main(self.args), 2)
        self.assertIn("reader rejected scene", self.output.getvalue())
        self.launch.assert_not_called()

    def test_interrupt_cleans_workspace_and_reports_stop(self):
        self.launch.side_effect = KeyboardInterrupt
        self.assertEqual(main(self.args), 130)
        self.assertFalse(self.launch.call_args.args[3].exists())
        self.probe.bind.assert_called_once_with(("127.0.0.1", 8080))
