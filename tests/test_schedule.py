"""Regression checks for the CPU Car2Sim resolver with no NVIDIA installation."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from alpasim_pipeline.training.recipe import DEFAULT_CAMERAS, STATIC_3DGUT, VISUAL, resolve_recipe
from tests.fixtures import TemporaryWorkspace

PROFILE = Path(__file__).resolve().parents[1] / "configs/config.yaml"
END = "model.strategy.add.end_iteration"


class ScheduleTests(unittest.TestCase):
    def test_reference_and_rescaling(self):
        for iterations, end in ((30000, 25000), (10000, 8300), (120, 100)):
            with self.subTest(iterations=iterations):
                recipe = resolve_recipe(
                    PROFILE,
                    overrides={"iterations": iterations, "advanced": {"checkpoint_interval": None}},
                )
                params = recipe["native"]
                self.assertEqual(recipe["recipe"], VISUAL)
                self.assertEqual(params[END], end)
                self.assertEqual(params["model.strategy.relocate.end_iteration"], end)
                self.assertEqual(params["trainer.max_steps"], -1)
                self.assertEqual(params["trainer.max_epochs"], 1)
                self.assertEqual(params["dataset.n_samples_per_epoch"], iterations)
                self.assertEqual(params["trainer.world_size"], 1)
                self.assertEqual(params["datamodule.train_batch_size"], 1)
                self.assertEqual(params["checkpoint.every_n_train_steps"], iterations)
                self.assertTrue(params["checkpoint.save_on_train_epoch_end"])
                self.assertEqual(params["model.strategy.perturb.end_iteration"], iterations)
                self.assertEqual(
                    params["model.post_processing.b.scheduler_decay_max_steps"], iterations
                )
                self.assertFalse(recipe["official"])
                self.assertFalse(recipe["inputs_verified"])

    def test_manual_native_and_conflict(self):
        cfg = {"iterations": 10000, "advanced": {"densify_end": 8000}}
        resolved = resolve_recipe(cfg)
        self.assertEqual(resolved["native"][END], 8000)
        self.assertEqual(resolved["sources"][END], "advanced.densify_end")
        review = resolve_recipe(
            {"iterations": 10000, "native": {END: 9000, "loss.rgb.lambda_": 0.55}}
        )
        self.assertEqual(review["native"][END], 9000)
        self.assertIn("++loss.rgb.lambda_=0.55", review["args"])
        with self.assertRaisesRegex(ValueError, "advanced.densify_end.*native"):
            resolve_recipe(cfg, overrides={"native": {END: 9000}})

    def test_checkpoints_include_the_final_step(self):
        recipe = resolve_recipe({"iterations": 10000, "advanced": {"checkpoint_interval": 3000}})
        self.assertEqual(recipe["checkpoint_requested"], 3000)
        self.assertEqual(recipe["checkpoint_interval"], 2500)
        self.assertEqual(10000 % recipe["checkpoint_interval"], 0)
        self.assertEqual(
            10000,
            resolve_recipe({"iterations": 10000, "advanced": {"checkpoint_interval": 20000}})[
                "checkpoint_interval"
            ],
        )

    def test_six_views_use_lidar_free_recipe(self):
        names = DEFAULT_CAMERAS + ["camera_front_left", "camera_front_right"]
        inputs = {
            "sequence_id": "new",
            "ncore": "/data/with spaces",
            "cameras": names,
        }
        visual = resolve_recipe({}, inputs)
        self.assertEqual(visual["recipe"], VISUAL)
        self.assertEqual(visual["native"]["dataset.train_camera_ids"], names)
        self.assertIn('++dataset.path="/data/with spaces/new.ncore4.json"', visual["args"])
        self.assertEqual(visual["native"]["dataset.lidar_ids"], [])
        self.assertFalse(visual["native"]["dataset.use_real_lidar_rays"])
        key = "model.layers.background.initialization.path"
        self.assertNotIn(key, visual["native"])

    def test_reference_presets_are_isolated(self):
        static = resolve_recipe(PROFILE, overrides={"recipe": "static_3dgut"})
        params = static["native"]
        self.assertEqual(static["recipe"], STATIC_3DGUT)
        self.assertEqual(static["iterations"], 3200)
        self.assertEqual(static["checkpoint_interval"], 3200)
        self.assertFalse(params["dataset.aux_data"])
        self.assertEqual(params["dataset.val_camera_ids"], DEFAULT_CAMERAS)
        self.assertEqual(params["model.strategy.add.max_n_gaussians"], 1000000)
        self.assertEqual(params["datamodule.train_num_workers"], 0)
        self.assertEqual(params[END], 25000)
        self.assertNotIn("loss.semantic.start_step", params)
        self.assertNotIn("model.post_processing.b.scheduler_decay_max_steps", params)
        self.assertIn(
            "model/gaussians/initialization@model.layers.background.initialization=ply",
            static["args"],
        )
        self.assertEqual(resolve_recipe(static["profile"])["args"], static["args"])
        dynamic = resolve_recipe(PROFILE)
        self.assertEqual(dynamic["recipe"], VISUAL)
        self.assertTrue(dynamic["native"]["dataset.aux_data"])
        self.assertEqual(dynamic["native"]["model.strategy.add.max_n_gaussians"], 2300000)
        self.assertNotIn("checkpoint.monitor", dynamic["native"])
        self.assertFalse(
            any(
                arg.startswith(("++trainer.max_steps=", "++trainer.device_count="))
                for arg in dynamic["args"]
            )
        )
        with self.assertRaisesRegex(ValueError, "recipe"):
            resolve_recipe(PROFILE, overrides={"recipe": "other"})

    def test_static_input_and_checkpoint_binding(self):
        inputs = {"ncore": "/data", "sequence_id": "test", "seed_ply": "/data/seed.ply"}
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_recipe(PROFILE, inputs)
        cfg = {"recipe": "static_3dgut", "advanced": {"checkpoint_interval": 800}}
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_recipe(PROFILE, {"fused_ply": "road.ply"}, overrides=cfg)
        bound = resolve_recipe(PROFILE, inputs, overrides=cfg)
        self.assertEqual(
            bound["native"]["model.layers.background.initialization.path"], inputs["seed_ply"]
        )
        self.assertEqual(bound["checkpoint_interval"], 800)
        self.assertIsNone(bound["native"]["checkpoint.monitor"])
        self.assertEqual(bound["native"]["trainer.max_steps"], 3200)
        resumed = resolve_recipe(
            bound["profile"],
            inputs,
            resume={"checkpoint": "/fit/last.ckpt", "max_epochs": 2},
            overrides={"iterations": 6400},
        )
        self.assertEqual(resumed["recipe"], STATIC_3DGUT)
        self.assertEqual(resumed["native"]["trainer.max_steps"], 6400)

    def test_invalid_parameters(self):
        for cfg in (
            {"iterations": True},
            {"iterations": 1},
            {"iterations": 0},
            {"iteration": 400},
            {"point_cloud": "lidar"},
            {"point_cloud": "external"},
            {"cameras": ["unknown"]},
            {"cameras": ["camera_front", "camera_front"]},
            {"advanced": {"densify_start": 7000, "densify_end": 2000}},
            {"advanced": {"densify_interval": 0}},
            {"advanced": {"not_valid": 10}},
            {"native": {"trainer.max_steps": 22}},
            {"native": {"trainer.device_count": 2}},
            {"native": {"datamodule.train_batch_size": 2}},
            {"native": {"dataset.path": "/different"}},
            {"native": {"model.strategy.add.frequency": "false"}},
            {"native": {"++weird": 123}},
            {"native": {"a": "${oc.env:TEST}"}},
        ):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                resolve_recipe(cfg)

    def test_unavailable_inputs(self):
        with self.assertRaisesRegex(ValueError, "Missing training inputs"):
            resolve_recipe({}, {}, validate_inputs=True)
        with self.assertRaisesRegex(ValueError, "Official parsing requires"):
            resolve_recipe({}, official=True)

    def test_cpu_preview_is_repeatable_and_private(self):
        with TemporaryWorkspace() as tmp:
            root = Path(tmp)
            with patch("alpasim_pipeline.training.nurec.run_worker") as worker:
                result = resolve_recipe(PROFILE, output=root)
                worker.assert_not_called()
            self.assertEqual(result["iterations"], 30000)
            self.assertEqual(result["checkpoint_interval"], 30000)
            self.assertEqual(result["native"]["model.strategy.opacity_threshold"], 0.005)
            self.assertEqual(yaml.safe_load((root / "resolved.yaml").read_text()), result)
            self.assertEqual(
                json.loads((root / "overrides.json").read_bytes())[END],
                {"source": "schedule", "value": 25000},
            )
            with self.assertRaises(FileExistsError):
                resolve_recipe(PROFILE, output=root)

    def test_duplicate_training_keys(self):
        with TemporaryWorkspace() as tmp:
            file = Path(tmp) / "training.yaml"
            file.write_text("iterations: 50\niterations: 70\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                resolve_recipe(file)
