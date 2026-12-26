"""CPU-only checks for AlpaSim model selection, navigation and closed-loop evidence."""

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from alpasim_pipeline.cli import parser
from alpasim_pipeline.pipeline.artifacts import write
from alpasim_pipeline.simulation import closed_loop, rollout
from alpasim_pipeline.simulation.alpamayo import Navigation
from tests.fixtures import TemporaryWorkspace


def scene(planner=True):
    cameras = ["camera_front", "camera_left", "camera_right", "camera_rear"]
    if planner:
        cameras.extend(["camera_front_left", "camera_front_right"])
    return {
        "frame_counts": dict.fromkeys(cameras, 80),
        "first_frame_end_us": dict.fromkeys(cameras, 1),
        "trajectory_us": [0, 8_000_000],
        "uuid": "91d64482-4b17-4ff4-8daf-79191a799b84",
        "scene_id": "test",
    }


class ClosedLoopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryWorkspace()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.usdz = self.root / "scene.usdz"
        self.usdz.touch()

    def arguments(self, model="edge", *extra):
        return parser().parse_args(
            [
                "closed-loop",
                "--usdz",
                str(self.usdz),
                "--output",
                str(self.root / "out"),
                "--model",
                model,
                *extra,
            ]
        )

    def test_real_views_only_and_budget(self):
        for planner, ids in ((True, [1, 0, 2, 3, 5]), (False, [1, 3, 5])):
            job = closed_loop.scene_plan(scene(planner))
            self.assertEqual(job["steps"], 79)
            self.assertEqual(list(job["camera_ids"].values()), ids)
        for steps in (23, 80):
            with self.assertRaises(ValueError):
                closed_loop.scene_plan(scene(), steps)
        for key in ("camera_front", "camera_left", "camera_front_right"):
            s = scene()
            del s["frame_counts"][key]
            with self.assertRaises(ValueError):
                closed_loop.scene_plan(s)

    def test_auto_steps_follow_sensorsim_exposure_and_exclusive_stop(self):
        report = scene(False)
        start = 1_780_826_321_601_000
        report["frame_counts"] = dict.fromkeys(report["frame_counts"], 200)
        report["first_frame_end_us"] = dict.fromkeys(report["frame_counts"], start + 1)
        report["trajectory_us"] = [start, start + 19_900_001]
        job = closed_loop.scene_plan(report)
        self.assertEqual(job["steps"], 198)
        with self.assertRaisesRegex(ValueError, "198"):
            closed_loop.scene_plan(report, 199)
        self.assertEqual(closed_loop.scene_plan(report, 198)["steps"], 198)
        # One more valid microsecond permits a full extra tick.
        report["trajectory_us"][1] += 1
        self.assertEqual(closed_loop.scene_plan(report)["steps"], 199)

    def test_only_driver_views_anchor_the_first_frame(self):
        report = scene(False)
        report["first_frame_end_us"].update(
            camera_front=300_001, camera_left=200_001, camera_right=300_001
        )
        # The earlier rear view is unused. The left shutter closes first.
        self.assertEqual(closed_loop.scene_plan(report)["steps"], 77)

    def test_navigation_distance_uses_observed_motion(self):
        nav = Navigation({"seed": 123, "distance": 8, "navigation": "U-turn in {distance} meters."})
        for i, (x, y, d) in enumerate([(0, 0, 8), (3, 4, 3), (7, 4, 0)]):
            point = SimpleNamespace(x=x, y=y)
            row = nav.next(
                SimpleNamespace(timestamp_us=i * 100000, pose=SimpleNamespace(vec=point))
            )
            self.assertEqual(row["text"], f"U-turn in {d} meters.")
            self.assertEqual(row["seed"], 123 + i)

    def test_driver_config_and_warmup(self):
        ports = {"driver": 1, "renderer": 2, "controller": 3}
        for model, history, kind in (("edge", 21, "alpamayo2_edge"), ("super", 4, "alpamayo2")):
            for planner in (False, True):
                p = self.root / f"{model}-{planner}"
                p.mkdir()
                job = dict(
                    closed_loop.scene_plan(scene(planner)),
                    model=model,
                    output=str(p),
                    usdz=str(self.usdz),
                    environment={model + "_weights": "weights"},
                )
                rollout.configure(job, ports)
                cfg = yaml.safe_load((p / "driver_config.yaml").read_bytes())
                sim = yaml.safe_load((p / "user.yaml").read_bytes())["simulation_config"]
                self.assertEqual(cfg["inference"]["context_length"], history)
                self.assertEqual(cfg["model"]["model_type"], kind)
                self.assertEqual(
                    cfg["inference"]["use_cameras"], [r["logical_id"] for r in sim["cameras"]]
                )
                self.assertEqual(sim["force_gt_duration_us"], 2200000)
                self.assertFalse(sim["send_recording_ground_truth"])
                self.assertTrue((p / "scenes" / (job["uuid"] + ".usdz")).samefile(self.usdz))

    def test_preflight_does_not_start_services(self):
        job = {"check_only": True}
        with (
            patch.object(rollout, "configure"),
            patch.object(rollout, "allocate_ports", return_value={}),
            patch.object(rollout, "commands", return_value={}),
            patch.object(rollout, "preflight") as check,
            patch.object(rollout, "run_services") as run,
        ):
            rollout.execute_rollout(job)
        check.assert_called_once()
        run.assert_not_called()

    def test_controller_and_model_must_both_participate(self):
        job = closed_loop.scene_plan(scene(False))
        times = [i * 100000 for i in range(80)]
        cameras = dict.fromkeys(job["camera_ids"], times)
        req = times[22:-1]
        plans = [{"timestamp_us": t} for t in req]
        rollout.validate_timeline(job, cameras, req, plans, 79)
        for views, calls, outputs, steps in [
            (dict.fromkeys(job["camera_ids"], times[:-1]), req[:-1], plans[:-1], 78),
            (
                dict.fromkeys(job["camera_ids"], times[:29] + times[30:] + [8_000_000]),
                req,
                plans,
                79,
            ),
            (cameras, [], [], 79),
            (cameras, req, plans[:-1], 79),
            (cameras, req, plans, 0),
            ({"camera_front": times}, req, plans, 79),
        ]:
            with self.assertRaises(ValueError):
                rollout.validate_timeline(job, views, calls, outputs, steps)

    def test_model_selection_is_isolated(self):
        def launch(task, job, env, scratch):
            self.assertEqual(task, "closed-loop")
            self.assertNotIn("edge_python", env)
            self.assertEqual(job["driver_gpu"], 1)
            self.assertEqual(job["navigation"], "Stay left.")
            write(Path(job["output"]) / "preflight.json", {"verified": True, "model": "super"})

        settings = {
            "DEPS": str(self.root),
            "LINGXI_ALPASIM_PYTHON": sys.executable,
            "LINGXI_SUPER_PYTHON": sys.executable,
        }
        for k in (
            "LINGXI_ALPASIM_ROOT",
            "LINGXI_NUREC_ROOT",
            "LINGXI_SUPER_ROOT",
            "LINGXI_SUPER_WEIGHTS",
        ):
            settings[k] = str(self.root)
        args = self.arguments(
            "super", "--check-only", "--navigation", "Stay left.", "--driver-gpu", "1"
        )
        with (
            patch.dict(os.environ, settings, clear=True),
            patch.object(closed_loop, "verify", return_value=scene()),
            patch.object(closed_loop, "launch", side_effect=launch),
            patch.object(closed_loop, "make_video") as video,
        ):
            result = closed_loop.run_closed_loop(args)
            video.assert_not_called()
            self.assertTrue(json.loads(result.read_bytes())["verified"])
            with self.assertRaises(FileExistsError):
                closed_loop.run_closed_loop(args)
