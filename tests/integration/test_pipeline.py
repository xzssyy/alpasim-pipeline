"""Run isolation, cache invalidation and CLI safety with no GPU or network."""

import errno
import io
import os
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from alpasim_pipeline.cli import main
from alpasim_pipeline.pipeline import runner
from alpasim_pipeline.pipeline.artifacts import cached, read, run_record, sha256, write
from alpasim_pipeline.training import train as training
from tests.fixtures import TemporaryWorkspace
from tests.test_geometry import HAS_GEOMETRY, make_scene

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / "configs/config.yaml"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        env = patch.dict(os.environ, {"DEPS": str(self.base / "deps")})
        env.start()
        self.addCleanup(env.stop)

    def cli(self, *args, expected=0):
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            code = main(list(map(str, args)))
        self.assertEqual(code, expected, stream.getvalue())
        return stream.getvalue()

    def test_cli_switches_profile_without_editing_defaults(self):
        out = self.base / "static"
        self.cli("check", "--config", TRAINING, "--recipe", "static_3dgut", "--output", out)
        result = read(out / "status.json")["result"]
        self.assertEqual(result["recipe"], "static_3dgut")
        self.assertEqual(result["iterations"], 3200)

    def test_no_overwrite_and_check_starts_no_gpu_job(self):
        target = self.base / "preview"
        args = [
            "check",
            "--training",
            TRAINING,
            "--iterations",
            10000,
            "--output",
            target,
        ]
        with patch(
            "alpasim_pipeline.training.nurec.run_worker", side_effect=AssertionError("GPU work")
        ):
            self.cli(*args)
            prior = read(target / "status.json")
            self.assertEqual(prior["result"]["densify_end"], 8300)
            self.assertEqual(prior["result"]["iterations"], 10000)
            self.assertEqual(prior["status"], "complete")
            self.cli(*args, expected=2)
            self.assertEqual(prior, read(target / "status.json"))

    @unittest.skipUnless(HAS_GEOMETRY, "requires CPU image dependencies")
    def test_background_run_success_and_failure(self):
        scene, root = make_scene(self.base)
        config = self.base / "profile.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "adapter": "lingxiplanner",
                    "root": str(root),
                    "cameras": [vars(c) for c in scene.cameras],
                }
            )
        )
        args = [
            "run",
            "--background",
            "--config",
            config,
            "--training",
            TRAINING,
            "--cpu-only",
            "--until",
            "geometry",
        ]
        children = []
        spawn = subprocess.Popen

        def capture(*cmd, **opts):
            self.assertTrue(opts["start_new_session"])
            self.assertEqual(opts["stdin"], subprocess.DEVNULL)
            children.append(spawn(*cmd, **opts))
            return children[-1]

        with patch("alpasim_pipeline.cli.subprocess.Popen", side_effect=capture):
            self.cli(*args, "--output", root / "invalid", expected=2)
            self.assertFalse(children)
            for label, code in [("complete", 0), ("failed", 2)]:
                dst = self.base / f"job {label}"
                opts = args + ["--output", dst]
                if code:
                    opts += ["--workers", "0"]
                reply = self.cli(*opts)
                self.assertIn(f"PID={children[-1].pid}", reply)
                log = dst.with_suffix(".log")
                self.assertEqual(children[-1].wait(timeout=90), code, log.read_text())
                status = read(dst / "status.json")
                self.assertEqual(status["status"], label)
                if code:
                    self.assertIn("error", status)
                    self.assertIn("Error:", log.read_text())
                else:
                    self.assertEqual(status["result"]["last_stage"], "geometry")
                    self.assertIn("geometry", log.read_text())
                self.cli(*opts, expected=2)
            self.assertEqual(len(children), 2)

    def test_failed_attempt_is_not_reused(self):
        def interrupt(path):
            (path / "unfinished.usdz").touch()
            raise RuntimeError("interrupted")

        def build(path):
            (path / "file").write_bytes(b"complete")

        with self.assertRaises(RuntimeError), run_record(self.base, "prepare", {}):
            cached(self.base, "example", "key", interrupt)
        self.assertEqual(read(self.base / "status.json")["status"], "failed")
        path, used = cached(self.base, "example", "key", build)
        self.assertFalse(used)
        self.assertTrue(cached(self.base, "example", "key", interrupt)[1])
        (path / "file").write_bytes(b"changed")
        self.assertFalse(cached(self.base, "example", "key", build)[1])
        with patch("alpasim_pipeline.pipeline.artifacts.version", return_value="new"):
            self.assertFalse(cached(self.base, "example", "key", build)[1])
        with self.assertRaises(ValueError):
            cached(self.base, "invalid", "key", lambda path: None)

    def test_training_cannot_pass_without_reader(self):
        with (
            patch.object(training, "check", return_value={}),
            patch("alpasim_pipeline.training.nurec.fit", return_value={"usdz": "dummy.usdz"}),
            patch.object(training, "read", return_value={}),
            patch.object(training, "verify", side_effect=RuntimeError("bad rig")),
        ):
            with self.assertRaisesRegex(RuntimeError, "bad rig"):
                runner.train({}, {"ncore": str(self.base), "sequence_id": "sample"}, self.base, {})
            self.assertFalse((self.base / "artifact.json").exists())

    def test_run_dispatch_and_cpu_stop(self):
        inputs = {"manifest": "example"}
        with (
            patch.object(runner, "prepare", return_value=inputs),
            patch.object(runner, "check") as check,
            patch.object(runner, "train", return_value={"usdz": "fitted.usdz"}) as train,
            patch.object(runner, "replay", return_value="replay.json") as replay,
        ):
            cpu = runner.run(None, {}, self.base, {}, cpu_only=True)
            self.assertFalse(cpu["training_started"])
            check.assert_called_once()
            train.assert_not_called()
            replay.assert_not_called()
            full = runner.run(None, {}, self.base, {})
            self.assertEqual(full["last_stage"], "replay")
            self.assertEqual(full["manifest"], "example")
            self.assertEqual(full["replay"], "replay.json")
            self.assertEqual(full["video"], str(self.base / "replay/front.mp4"))
            self.assertNotIn("summary", full)
            self.assertFalse((self.base / "evaluation").exists())
            train.assert_called_once()
            replay.assert_called_once()

    def test_run_usdz_uses_manifest_and_skips_both_drivers_and_replay(self):
        root = self.base / "recordings"
        (root / "0000540.clip/Data").mkdir(parents=True)
        output = self.base / "drive-0000540"

        def fit(profile, inputs, target, env):
            target.mkdir()
            scene = target / "last.usdz"
            scene.write_bytes(b"verified scene fixture")
            return write(
                target / "artifact.json",
                {
                    "status": "verified",
                    "usdz": str(scene),
                    "sha256": sha256(scene),
                },
            )

        with (
            patch.dict(os.environ, {"LINGXIDRIVE_ROOT": str(root)}),
            patch.object(runner, "prepare", return_value={"manifest": "example"}) as prepare,
            patch.object(runner, "train", side_effect=fit) as train,
            patch.object(runner, "check_driver_environment") as driver,
            patch.object(runner, "drive") as drive,
            patch.object(runner, "replay") as replay,
        ):
            stdout = self.cli(
                "run",
                "--until",
                "usdz",
                "--scenes",
                REPO / "tests/data/mixed-scenes.json",
                "--sequence",
                "0000540.clip",
                "--output",
                output,
            )
        self.assertEqual(prepare.call_args.kwargs["until"], "inputs")
        self.assertEqual(prepare.call_args.args[0].adapter, "lingxidrive")
        env = prepare.call_args.args[3]
        self.assertIn("segmentation_weights", env)
        self.assertIn("alpasim_python", env)
        self.assertNotIn("edge_python", env)
        self.assertNotIn("super_python", env)
        train.assert_called_once()
        driver.assert_not_called()
        drive.assert_not_called()
        replay.assert_not_called()
        status = read(output / "status.json")
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["result"]["last_stage"], "usdz")
        self.assertIn("scene.usdz", stdout)
        scene = output / "scene.usdz"
        self.assertFalse(scene.is_symlink())
        self.assertEqual(sha256(scene), read(output / "training/artifact.json")["sha256"])

    def test_usdz_rejects_conflicting_targets_before_work(self):
        output = self.base / "conflicting"
        for flags in (["--cpu-only"], ["--model", "edge"], ["--model", "super"]):
            self.assertIn(
                "--until usdz",
                self.cli("run", "--until", "usdz", *flags, "--output", output, expected=2),
            )
        self.assertFalse(output.exists())

    def test_usdz_fallback_only_publishes_validated_bytes(self):
        scene = self.base / "last.usdz"
        scene.write_bytes(b"test")
        artifact = {"usdz": str(scene), "status": "pending_reader", "sha256": "wrong"}
        with self.assertRaisesRegex(ValueError, "unverified"):
            runner._publish_usdz(artifact, self.base)
        artifact["status"] = "verified"
        with patch.object(runner.os, "link", side_effect=OSError(errno.EXDEV, "no links")):
            with self.assertRaisesRegex(ValueError, "differs"):
                runner._publish_usdz(artifact, self.base)
            self.assertFalse((self.base / "scene.usdz").exists())
            artifact["sha256"] = sha256(scene)
            result = runner._publish_usdz(artifact, self.base)
        self.assertEqual(result.read_bytes(), scene.read_bytes())

    @unittest.skipUnless(HAS_GEOMETRY, "Install CPU dependencies")
    def test_prepare_cli_cache_and_io_limits(self):
        scene, root = make_scene(self.base)
        config = self.base / "profile.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "adapter": "lingxiplanner",
                    "root": str(root),
                    "cameras": [vars(c) for c in scene.cameras],
                    "start": 1,
                }
            )
        )
        args = [
            "--config",
            config,
            "--training",
            TRAINING,
            "--cache",
            self.base / "cache",
            "--cpu-only",
        ]
        self.cli("prepare", *args, "--output", root / "forbidden", expected=2)
        self.assertFalse((root / "forbidden").exists())
        self.cli(
            "prepare",
            *args,
            "--until",
            "inputs",
            "--segment-device",
            "cuda",
            "--output",
            self.base / "unsafe",
            expected=2,
        )
        self.cli("prepare", *args, "--output", self.base / "first")
        self.cli("run", *args, "--until", "geometry", "--output", self.base / "second")
        a, b = (read(self.base / k / "inputs.json") for k in ("first", "second"))
        self.assertEqual(a["manifest"], b["manifest"])
        self.assertTrue(read(self.base / "second/stages.json")["stages"]["geometry"]["reused"])
        self.assertEqual(len(read(a["manifest"])["rows"]), 4)
        calibration = root / "calib.json"
        data = read(calibration)
        data["camera"][0]["intrinsics_params"][0] += 1
        import json

        calibration.write_text(json.dumps(data))
        self.cli("prepare", *args, "--output", self.base / "third")
        self.assertNotEqual(a["manifest"], read(self.base / "third/inputs.json")["manifest"])

    def test_missing_inputs_and_partial_artifact(self):
        self.cli(
            "train",
            "--training",
            TRAINING,
            "--inputs",
            self.base / "absent",
            "--output",
            self.base / "train",
            expected=2,
        )
        usdz = self.base / "empty.usdz"
        usdz.touch()
        self.cli("verify", "--usdz", usdz, "--output", self.base / "verify", expected=2)
        self.assertEqual(read(self.base / "verify/status.json")["status"], "failed")
