"""Exercise both continuation modes using Lightning-shaped, tensor-free fixtures."""

import io
import pickle
import unittest
import zipfile
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from alpasim_pipeline.cli import main
from alpasim_pipeline.pipeline.artifacts import read, write
from alpasim_pipeline.training.compat import verify_restore
from alpasim_pipeline.training.recipe import resolve_recipe
from alpasim_pipeline.training.resume import plan
from tests.fixtures import TemporaryWorkspace


class ResumeTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.stdout = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(self.stdout))
        self.root = Path(stack.enter_context(TemporaryWorkspace())).resolve()
        self.run = self.root / "recording"
        self.output = self.root / "extended"
        self.fit = self.run / "training/fit"
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "adapter: auto\nenvironment: {gpu: 1}\ntraining: {iterations: 9999}\n"
        )
        self.args = ["resume", "--run", str(self.run), "--config", str(self.config)]
        self.inputs = write(
            self.run / "inputs.json",
            {
                "sequence_id": "scene",
                "ncore": str(self.root / "ncore"),
                "cameras": ["camera_front"],
            },
        )
        profile = {
            "iterations": 10000,
            "advanced": {"checkpoint_interval": 2500},
            "native": {"model.strategy.opacity_threshold": 0.004},
        }
        self.original = resolve_recipe(profile, self.inputs, output=self.fit)
        write(self.fit / "request.json", dict(self.original, action="fit"))
        self.ckpt = self.fit / "runs/id/checkpoints/last.ckpt"
        self.ckpt.parent.mkdir(parents=True)
        self.checkpoint(10000)
        self.old = self.run / "scene.usdz"
        self.old.write_bytes(b"original")

    def checkpoint(self, step, epoch=0):
        with zipfile.ZipFile(self.ckpt, "w") as z:
            z.writestr(
                "archive/data.pkl",
                pickle.dumps({"epoch": epoch, "global_step": step, "state_dict": {}}, protocol=2),
            )

    def test_resume_old_request_without_recipe_selector(self):
        request = read(self.fit / "request.json")
        request["profile"].pop("recipe")
        write(self.fit / "request.json", request)
        inputs, profile, resume = plan(self.run, 30000)
        self.assertEqual(profile["recipe"], "car2sim_lidarfree")
        self.assertEqual(
            resolve_recipe(profile, inputs, resume=resume)["recipe"], request["recipe"]
        )

    def test_static_resume_binds_original_seed(self):
        inputs = dict(self.inputs, seed_ply=str(self.root / "seed.ply"))
        write(self.run / "inputs.json", inputs)
        request = resolve_recipe({"recipe": "static_3dgut"}, inputs)
        request["native"]["out_dir"] = str(self.fit / "runs")
        write(self.fit / "request.json", dict(request, action="fit"))
        self.checkpoint(3200)
        _, profile, resume = plan(self.run, 6400)
        self.assertEqual(profile["recipe"], "static_3dgut")
        self.assertEqual(resume["start_step"], 3200)
        write(self.run / "inputs.json", dict(inputs, seed_ply=str(self.root / "other/seed.ply")))
        with self.assertRaisesRegex(ValueError, "do not match"):
            plan(self.run, 6400)

    def test_recover_preserves_schedule_and_original_target(self):
        self.checkpoint(7500)
        inputs, profile, resume = plan(self.run, None)
        self.assertEqual(resume["mode"], "recover")
        self.assertEqual(resume["start_step"], 7500)
        bound = resolve_recipe(profile, inputs, output=self.output, resume=resume)
        self.assertEqual(bound["iterations"], 10000)
        for key, val in self.original["native"].items():
            if key != "out_dir":
                self.assertEqual(bound["native"][key], val)
        self.assertEqual(bound["native"]["resume"], str(self.ckpt))
        self.assertIs(bound["native"]["resume_weights_only"], False)
        self.assertIsNone(bound["native"]["checkpoint.monitor"])
        self.assertFalse(bound["native"]["checkpoint.strip_optimizer"])

    def test_extend_uses_absolute_steps_and_opens_next_epoch(self):
        inputs, profile, resume = plan(self.run, 30000)
        self.assertEqual(resume["mode"], "extend")
        self.assertEqual(resume["start_step"], 10000)
        bound = resolve_recipe(profile, inputs, output=self.output, resume=resume)
        self.assertEqual(bound["native"]["trainer.max_steps"], 30000)
        self.assertEqual(bound["native"]["trainer.max_epochs"], 2)
        self.assertEqual(bound["native"]["model.strategy.add.end_iteration"], 25000)
        self.assertEqual(bound["native"]["model.strategy.opacity_threshold"], 0.004)
        self.assertEqual(bound["checkpoint_interval"], 2500)
        self.assertEqual(bound["native"]["out_dir"], str(self.output / "runs"))
        self.assertEqual(bound["continuation"], resume)
        self.assertEqual(self.old.read_bytes(), b"original")

    def test_recover_second_epoch(self):
        self.checkpoint(7500, epoch=1)
        inputs, profile, resume = plan(self.run, None)
        bound = resolve_recipe(profile, inputs, resume=resume)
        self.assertEqual(bound["native"]["trainer.max_epochs"], 2)

    def test_mid_extension_preserves_epoch_limit_even_if_epoch_counter_stays_zero(self):
        request = read(self.fit / "request.json")
        request["native"]["trainer.max_epochs"] = 2
        write(self.fit / "request.json", request)
        self.checkpoint(7500, epoch=0)
        inputs, profile, resume = plan(self.run, None)
        bound = resolve_recipe(profile, inputs, resume=resume)
        self.assertEqual(bound["native"]["trainer.max_epochs"], 2)

    def test_standalone_train_layout(self):
        self.fit.rename(self.run / "fit")
        request = read(self.run / "fit/request.json")
        request["native"]["out_dir"] = str(self.run / "fit/runs")
        write(self.run / "fit/request.json", request)
        self.assertEqual(plan(self.run, 30000)[2]["start_step"], 10000)

    def test_cli_only_publishes_new_verified_result(self):
        def train(profile, inputs, output, env, *, resume):
            self.assertEqual(profile["iterations"], 30000)
            self.assertEqual(env["gpu"], 1)
            self.assertEqual(resume["start_step"], 10000)
            self.assertEqual(inputs, self.inputs)
            output.mkdir(parents=True)
            (output / "last.usdz").write_bytes(b"new")
            return {"status": "verified", "usdz": str(output / "last.usdz"), "steps": 30000}

        with patch("alpasim_pipeline.training.train.train", side_effect=train):
            args = self.args + ["--iterations", "30000", "--output", str(self.output)]
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args), 2)
        self.assertEqual(read(self.output / "inputs.json"), self.inputs)
        self.assertEqual((self.output / "scene.usdz").read_bytes(), b"new")
        self.assertEqual(self.old.read_bytes(), b"original")
        self.assertEqual(read(self.output / "status.json")["status"], "complete")

    def test_detach_recovers_to_sibling(self):
        self.checkpoint(5000)
        with patch("alpasim_pipeline.cli.subprocess.Popen") as start:
            self.assertEqual(main(self.args + ["--background"]), 0)
        cmd = start.call_args.args[0]
        self.assertIn("resume", cmd)
        self.assertNotIn("--background", cmd)
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        self.assertTrue((self.root / "recording-resume-10000.log").is_file())

    def test_reject_fallback_and_overwrite(self):
        with patch("alpasim_pipeline.training.train.train") as train:
            for target in (None, 0, 9999, 10000):
                args = [] if target is None else ["--iterations", str(target)]
                self.assertEqual(main(self.args + args), 2)
            self.checkpoint(2500)
            self.assertEqual(main(self.args + ["--output", str(self.run / "nested")]), 2)
            self.ckpt.write_bytes(b"not a checkpoint")
            self.assertEqual(main(self.args), 2)
            self.ckpt.unlink()
            self.assertEqual(main(self.args), 2)
            train.assert_not_called()

    def test_reject_mismatched_input_and_ambiguous_checkpoint(self):
        other = self.fit / "runs/other/checkpoints/last.ckpt"
        other.parent.mkdir(parents=True)
        other.write_bytes(self.ckpt.read_bytes())
        with self.assertRaisesRegex(ValueError, "one last.ckpt"):
            plan(self.run, 30000)
        other.unlink()
        write(self.run / "inputs.json", dict(self.inputs, sequence_id="other"))
        with self.assertRaisesRegex(ValueError, "do not match"):
            plan(self.run, 30000)

    def test_failure_is_not_published(self):
        self.checkpoint(5000)
        with patch(
            "alpasim_pipeline.training.train.train", side_effect=RuntimeError("restore failed")
        ):
            self.assertEqual(main(self.args + ["--output", str(self.output)]), 2)
        self.assertEqual(read(self.output / "status.json")["status"], "failed")
        self.assertFalse((self.output / "scene.usdz").exists())

    def test_rebind_mcmc_only_after_real_optimizer_restore(self):
        module = Mock()
        trainer = Mock(global_step=10000, optimizers=[Mock(state={})])
        with self.assertRaises(RuntimeError):
            verify_restore(trainer, module, 10000)
        trainer.optimizers[0].state[0] = {"step": 10000}
        with self.assertRaises(RuntimeError):
            verify_restore(trainer, module, 12500)
        module.model.refresh_mcmc_scenes.assert_not_called()
        verify_restore(trainer, module, 10000)
        module.model.refresh_mcmc_scenes.assert_called_once_with()

    def test_no_resume_via_native_fields(self):
        for key in ("resume", "resume_weights_only"):
            with self.assertRaisesRegex(ValueError, "Managed field"):
                resolve_recipe({"native": {key: "another.ckpt"}})
