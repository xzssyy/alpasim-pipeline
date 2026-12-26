"""CLI and Python contracts shared by the README stages, without GPU workloads."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from alpasim_pipeline.cli import main, parser
from alpasim_pipeline.environment import check
from alpasim_pipeline.pipeline import runner
from tests.fixtures import TemporaryWorkspace

ROOT = Path(__file__).resolve().parents[2]


class StageTests(unittest.TestCase):
    def test_check_env_matches_script_on_invalid_config(self):
        with TemporaryWorkspace() as tmp:
            args = ["--environment", str(Path(tmp) / "missing.yaml")]
            commands = (["tool/check_env.py"], ["-m", "alpasim_pipeline", "check-env"])
            outputs = []
            for cmd in commands:
                proc = subprocess.run(
                    [sys.executable, "-B", *cmd, *args],
                    cwd=ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("[SKIP]", proc.stdout)
                outputs.append(proc.stdout)
            self.assertEqual(*outputs)

    def test_only_check_env_calls_runtime_diagnostics(self):
        with patch.object(check, "check_environment", return_value=0) as probe:
            self.assertEqual(main(["check-env"]), 0)
            probe.assert_called_once_with(Path("configs/config.yaml"), None)
            self.assertEqual(main(["check-env", "--model", "edge"]), 0)
            probe.assert_called_with(Path("configs/config.yaml"), "edge")

    def test_prepare_and_train_reuse_the_same_profile(self):
        for name in ["prepare", "check", "train", "run"]:
            args = [name, "--output", "example"]
            if name in {"prepare", "run"}:
                args.extend(["--config", "configs/config.yaml"])
            if name == "train":
                args.extend(["--inputs", "inputs.json"])
            profile = parser().parse_args(args).config
            self.assertEqual(profile.name, "config.yaml")
            self.assertTrue((ROOT / profile).is_file())

    def test_partial_preparation_never_reaches_nurec(self):
        with (
            TemporaryWorkspace() as tmp,
            patch("alpasim_pipeline.training.nurec.run_worker") as worker,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()) as errors,
        ):
            base = Path(tmp)
            env = patch.dict(os.environ, {"DEPS": str(base / "deps")})
            env.start()
            self.addCleanup(env.stop)
            manifest = base / "inputs.json"
            for stage in ("geometry", "ncore"):
                manifest.write_text(json.dumps({"until": stage}), encoding="utf-8")
                for cmd in ("check", "train"):
                    out = base / f"{cmd}-{stage}"
                    args = [cmd, "--inputs", str(manifest), "--output", str(out)]
                    self.assertEqual(main(args), 2)
                    self.assertIn("prepare --until inputs", (out / "status.json").read_text())
                    self.assertFalse((out / "artifact.json").exists())
            self.assertEqual(errors.getvalue().count("prepare --until inputs"), 4)
            worker.assert_not_called()

    def test_orchestration_uses_the_stage_implementations(self):
        from alpasim_pipeline.data.prepare import prepare
        from alpasim_pipeline.simulation.reader import verify
        from alpasim_pipeline.simulation.replay import replay
        from alpasim_pipeline.training.train import check, train

        for fn in (prepare, check, train, verify, replay):
            self.assertIs(getattr(runner, fn.__name__), fn)

    def test_previous_documented_imports_forward_to_current_implementations(self):
        from alpasim_pipeline import inspection, schema
        from alpasim_pipeline.data import inspection as data_inspection
        from alpasim_pipeline.data import schema as data_schema
        from alpasim_pipeline.trainers.nurec import fit
        from alpasim_pipeline.trainers.recipe import resolve_recipe
        from alpasim_pipeline.training import nurec, recipe

        self.assertIs(inspection.summarize, data_inspection.summarize)
        self.assertIs(schema.SceneRecord, data_schema.SceneRecord)
        self.assertIs(fit, nurec.fit)
        self.assertIs(resolve_recipe, recipe.resolve_recipe)

    def test_raw_adapter_has_no_vendor_or_training_imports(self):
        # Use a new interpreter to avoid modules imported by other tests.
        code = """
import sys
from alpasim_pipeline.config.data import load_config
from alpasim_pipeline.data import create_adapter
from alpasim_pipeline.data.inspection import summarize
from alpasim_pipeline.data.prepare import prepare
for adapter in ('lingxidrive', 'lingxiplanner'):
    create_adapter(load_config('configs/config.yaml', dataset=adapter, root='.'))
for name in ('torch', 'ncore', 'nurec', 'alpasim_runtime', 'alpasim_pipeline.training'):
    assert name not in sys.modules, name
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True)
