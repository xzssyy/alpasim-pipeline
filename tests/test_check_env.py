"""Exercise environment diagnostics without NVIDIA packages or GPU access."""

import io
import os
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alpasim_pipeline.environment import check as check_env
from alpasim_pipeline.environment.nurec_runtime import STATIC_3DGUT, VISUAL
from alpasim_pipeline.environment.runtime import alpasim_paths
from tests.fixtures import TemporaryWorkspace


class CheckerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "external installation"
        self.source.mkdir()

    def test_missing_source_never_falls_back_to_a_local_folder(self):
        with self.assertRaisesRegex(ValueError, "alpasim_root"):
            alpasim_paths({})
        with self.assertRaisesRegex(ValueError, "data_source_loader"):
            alpasim_paths({"alpasim_root": self.source})

    def create_external_sources(self):
        # A small vendor fixture exercises the actual child import path.
        modules = {
            "runtime/alpasim_runtime/data_source_loader.py": "class ArtifactDataSourceProvider: pass",
            "utils/alpasim_utils/artifact.py": "class Artifact: pass",
            "utils/alpasim_grpc/v0/runtime_pb2.py": "",
            "utils/utils_rs.py": "",
            "controller/alpasim_controller/server.py": "",
            "runtime/alpasim_runtime/runtime_context.py": "parse_simulator_config = None",
            "eval/eval/schema.py": "class EvalConfig: pass",
            "utils/alpasim_driver/__init__.py": "",
            "utils/alpasim_driver-1.dist-info/METADATA": "Name: alpasim-driver\nVersion: 1\n",
            "utils/alpasim_driver-1.dist-info/entry_points.txt": (
                "[alpasim.models]\nalpamayo2_edge = alpasim_driver:Edge\n"
                "alpamayo2 = alpasim_driver:Super\n"
            ),
        }
        for name, content in modules.items():
            path = self.source / "src" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        return self.source / "src/utils/alpasim_driver-1.dist-info/entry_points.txt"

    def test_default_check_rejects_missing_driver_registration(self):
        entries = self.create_external_sources()
        entries.write_text("[alpasim.models]\nalpamayo2 = alpasim_driver:Super\n")
        env = {"alpasim_root": self.source, "alpasim_python": sys.executable}
        with self.assertRaisesRegex(ValueError, "alpamayo2_edge"):
            check_env.check_alpasim(env, self.root)

    def test_external_sources_without_git_use_configured_python(self):
        self.create_external_sources()
        project = self.root / "project"
        project.mkdir()
        (project / ".git").mkdir()
        config = project / "site.yaml"
        config.write_text(
            f"alpasim_root: ../external installation\nalpasim_python: {sys.executable}\n"
        )
        with (
            patch.object(check_env, "ROOT", project),
            patch.object(check_env, "check_nurec", return_value="ok"),
            redirect_stdout(io.StringIO()) as output,
        ):
            code = check_env.main(["--environment", str(config)])
        self.assertEqual(code, 0, output.getvalue())
        self.assertIn(str(self.source), output.getvalue())
        self.assertIn("Git revision unavailable", output.getvalue())

    def test_external_git_revision_is_reported(self):
        (self.source / ".git").touch()
        for commit in (check_env.TESTED_COMMIT, "b" * 40):
            with patch("subprocess.run", return_value=SimpleNamespace(stdout=commit)):
                result = check_env.source_version(self.source)
                self.assertIn(commit[:12], result)
                self.assertEqual("differs" in result, commit != check_env.TESTED_COMMIT)

    def test_unset_dependencies_are_reported_before_launch(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(check_env, "check_alpasim") as reader,
            patch.object(check_env, "check_nurec") as probe,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(check_env.main([]), 1)
        reader.assert_not_called()
        probe.assert_not_called()
        self.assertIn("DEPS", output.getvalue())

    def test_config_error_is_nonzero_and_skips_probes(self):
        with (
            patch.object(check_env, "ROOT", self.root),
            patch.object(check_env, "check_nurec") as probe,
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(check_env.main([]), 1)
            probe.assert_not_called()
            self.assertIn("config.yaml", output.getvalue())

    def test_missing_runtime_does_not_hide_other_problems(self):
        config = self.root / "site.yaml"
        config.write_text("gpu: 0\n")
        with patch.object(check_env, "ROOT", self.root), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(check_env.main(["--environment", str(config)]), 1)
        for text in ("alpasim_python", "nurec_root", "alpasim_root"):
            self.assertIn(text, output.getvalue())

    def test_nurec_cpu_probe_and_version(self):
        env = {"nurec_root": str(self.root)}
        for file in (
            "run.py",
            STATIC_3DGUT,
            VISUAL,
            "apps/viewer/usdz_viewer.py",
            "nurec/config/parse.py",
        ):
            path = self.root / "app/run.runfiles/_main" / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        version = SimpleNamespace(version_string="26.10.26-3050e72b")
        modules = {
            "nurec": SimpleNamespace(__version__=version),
            "ncore.data.v4": SimpleNamespace(
                SequenceLoaderV4=object, SequenceComponentGroupsWriter=object
            ),
        }

        def launch(script, *args, **kwargs):
            with patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()) as output:
                runpy.run_path(str(script))
            return SimpleNamespace(stdout=output.getvalue())

        with patch(
            "alpasim_pipeline.environment.nurec_runtime.run_nurec", side_effect=launch
        ) as run:
            self.assertIn("26.10.26", check_env.check_nurec(env, self.root))
            self.assertIs(run.call_args.kwargs["gpu"], False)
            modules["nurec"].__version__ = "26.1.0-build"
            with self.assertRaisesRegex(ValueError, "26.10"):
                check_env.check_nurec(env, self.root)
