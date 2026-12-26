"""Test a fresh Edge install and the handoff from reconstruction to the selected driver."""

import io
import os
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from alpasim_pipeline.cli import main
from alpasim_pipeline.pipeline import runner
from alpasim_pipeline.pipeline.artifacts import read, write
from alpasim_pipeline.simulation import closed_loop
from tests.fixtures import TemporaryWorkspace
from tool import install_driver


class EdgeWorkflowTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(TemporaryWorkspace())).resolve()
        stack.enter_context(patch.dict(os.environ, {"DEPS": str(self.base)}, clear=True))
        self.output = self.base / "output"
        self.sdk = self.base / "alpamayo2-edge"
        self.venv = self.base / "envs/alpamayo2-edge"
        self.weights = self.base / "models/Alpamayo2-Edge"
        self.stdout = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(self.stdout))

    def cli(self, *args, expected=0):
        code = main([*map(str, args), "--output", str(self.output)])
        self.assertEqual(code, expected, self.stdout.getvalue())

    def test_install_isolated_from_project_and_reuse(self):
        def command(cmd, **kwargs):
            if cmd[:2] == ["git", "init"]:
                (cmd[-1] / "src/alpamayo2_edge").mkdir(parents=True)
                (cmd[-1] / "src/alpamayo2_edge/checkpoint.py").touch()
            elif cmd[:2] == ["uv", "venv"]:
                (cmd[-1] / "bin").mkdir(parents=True)
                (cmd[-1] / "bin/python").touch()
            elif cmd[:2] == ["uv", "sync"]:
                self.assertIn("--locked", cmd)
                self.assertEqual(kwargs["cwd"], self.sdk)
                self.assertTrue(
                    Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"]).is_relative_to(self.venv.parent)
                )
                self.assertNotIn("VIRTUAL_ENV", kwargs["env"])
            elif install_driver.MODEL in cmd:
                self.assertIn(install_driver.REVISION, cmd)
                cmd[-1].mkdir()
            elif cmd[1] == "-B":
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
                self.assertTrue(cmd[-1].is_dir())

        os.environ.update(UV_PROJECT_ENVIRONMENT="/project", VIRTUAL_ENV="/project")
        with patch.object(install_driver.subprocess, "run", side_effect=command) as call:
            install_driver.install(self.base)
            self.assertTrue(self.weights.exists())
            self.assertTrue((self.venv / "bin/python").is_file())
            self.assertEqual(os.environ["UV_PROJECT_ENVIRONMENT"], "/project")
            call.reset_mock()
            install_driver.install(self.base)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.args[0][1], "-B")

    def test_broken_external_python_not_replaced(self):
        os.environ["LINGXI_EDGE_PYTHON"] = str(self.base / "gone")
        with patch.object(install_driver.subprocess, "run") as call, self.assertRaises(ValueError):
            install_driver.install(self.base)
        call.assert_not_called()

    def test_failed_probe_does_not_publish_staged_weights(self):
        os.environ["LINGXI_EDGE_PYTHON"] = sys.executable
        (self.sdk / "src/alpamayo2_edge").mkdir(parents=True)
        (self.sdk / "src/alpamayo2_edge/checkpoint.py").touch()
        with (
            patch.object(install_driver, "download", side_effect=lambda _, w: w.mkdir()),
            patch.object(install_driver, "probe", side_effect=ValueError("invalid shard")),
            self.assertRaisesRegex(ValueError, "invalid shard"),
        ):
            install_driver.install(self.base)
        self.assertFalse(self.weights.exists())

    def run_args(self):
        return [
            "run",
            "--dataset",
            "lingxidrive",
            "--root",
            self.base / "recording",
            "--model",
            "edge",
        ]

    def simulate_input(self, frames=80, last_us=8_000_000):
        report = {
            "timestamp_us": [0, last_us],
            "cameras": {
                name: {"decoded_and_matched_jpegs": frames, "timestamp_us": [0, last_us]}
                for name in ("camera_front", "camera_left", "camera_right")
            },
        }
        write(self.base / "verification.json", report)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(closed_loop, "driver_environment", return_value={"gpu": 0})
        )
        self.probe = stack.enter_context(patch.object(runner, "check_driver_environment"))
        self.prepare = stack.enter_context(
            patch.object(
                runner,
                "prepare",
                return_value={
                    "ncore": str(self.base),
                    "sequence_id": "clip",
                    "manifest": "manifest.json",
                },
            )
        )
        self.train = stack.enter_context(
            patch.object(runner, "train", return_value={"usdz": "generated.usdz"})
        )
        self.drive = stack.enter_context(
            patch.object(runner, "drive", return_value=self.output / "closed-loop/front.mp4")
        )
        self.replay = stack.enter_context(patch.object(runner, "replay"))

    def test_run_passes_artifact_and_navigation_to_edge_without_replay(self):
        self.simulate_input()
        self.cli(
            *self.run_args(),
            "--navigation",
            "Turn in {distance} m",
            "--distance",
            30,
            "--driver-gpu",
            1,
        )
        self.probe.assert_called_once()
        self.train.assert_called_once()
        self.replay.assert_not_called()
        usdz, path, _, opts = self.drive.call_args.args
        self.assertEqual(usdz, "generated.usdz")
        self.assertEqual(path, self.output / "closed-loop")
        self.assertEqual(opts["navigation"], "Turn in {distance} m")
        self.assertEqual((opts["distance"], opts["driver_gpu"], opts["seed"]), (30, 1, 23300))
        self.assertEqual(read(self.output / "status.json")["result"]["last_stage"], "closed-loop")

    def test_cpu_checks_driver_and_native_config_but_stops_before_fit(self):
        self.simulate_input()
        with patch.object(runner, "check") as check:
            self.cli(*self.run_args(), "--cpu-only")
        self.assertTrue(check.call_args.kwargs["official"])
        self.probe.assert_called_once()
        self.train.assert_not_called()
        self.drive.assert_not_called()

    def test_early_errors_do_not_start_training(self):
        self.simulate_input(frames=20)
        self.cli(*self.run_args(), expected=2)
        self.train.assert_not_called()
        self.drive.assert_not_called()
        self.assertIn("2.2 s", self.stdout.getvalue())

    def test_reject_clipped_steps_before_training(self):
        self.simulate_input(frames=200, last_us=19_900_000)
        self.cli(*self.run_args(), "--steps", 199, expected=2)
        self.assertIn("198", self.stdout.getvalue())
        self.train.assert_not_called()
        self.drive.assert_not_called()

    def test_failed_driver_preflight_stops_before_preprocessing(self):
        self.simulate_input()
        self.probe.side_effect = RuntimeError("missing SDK")
        self.cli(*self.run_args(), expected=2)
        self.prepare.assert_not_called()
        self.assertEqual(read(self.output / "status.json")["status"], "failed")

    def test_driver_flags_cannot_silently_select_replay(self):
        self.simulate_input()
        self.cli(*self.run_args()[:-2], "--navigation", "Straight", expected=2)
        self.prepare.assert_not_called()

    def test_reuse_verified_artifact_without_fitting(self):
        artifact = self.base / "artifact.json"
        scene = self.base / "scene.usdz"
        scene.touch()
        write(
            artifact,
            {"status": "verified", "sequence_id": "clip", "usdz": str(scene), "sha256": "same"},
        )
        report = {
            "sha256": "same",
            "scene_id": "clip",
            "trajectory_us": [0, 8_000_000],
            "first_frame_end_us": {"camera_front": 1, "camera_left": 1, "camera_right": 1},
            "uuid": "91d64482-4b17-4ff4-8daf-79191a799b84",
            "frame_counts": {"camera_front": 80, "camera_left": 80, "camera_right": 80},
        }

        def preflight(task, job, env, scratch):
            self.assertEqual(task, "closed-loop")
            self.assertTrue(job["check_only"])
            self.assertEqual(job["usdz"], str(scene))
            self.assertEqual(job["steps"], 79)
            write(self.output / "preflight.json", {"verified": True, "model": "edge"})

        with (
            patch.object(closed_loop, "driver_environment", return_value={"gpu": 0}),
            patch.object(closed_loop, "verify", return_value=report),
            patch.object(closed_loop, "launch", side_effect=preflight),
            patch.object(runner, "train") as train,
        ):
            self.cli("closed-loop", "--artifact", artifact, "--model", "edge", "--check-only")
        train.assert_not_called()
        self.assertEqual(read(self.output / "status.json")["status"], "complete")

    def test_artifact_must_match_the_read_back_scene(self):
        artifact = self.base / "artifact.json"
        scene = self.base / "scene.usdz"
        scene.touch()
        write(
            artifact,
            {"status": "verified", "sequence_id": "clip", "usdz": str(scene), "sha256": "old"},
        )
        with (
            patch.object(closed_loop, "driver_environment", return_value={"gpu": 0}),
            patch.object(closed_loop, "verify", return_value={"sha256": "new"}),
            patch.object(closed_loop, "launch") as launch,
        ):
            self.cli(
                "closed-loop", "--artifact", artifact, "--model", "edge", "--check-only", expected=2
            )
        launch.assert_not_called()
        self.assertIn("identity differs", self.stdout.getvalue())
