"""Exercise fit bookkeeping and completion checks with no vendor packages or GPU."""

import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from alpasim_pipeline.training.compat import exposure_interval
from alpasim_pipeline.training.nurec import fit
from alpasim_pipeline.training.recipe import resolve_recipe
from tests.fixtures import TemporaryWorkspace


def simulate(inputs, recipe, output):
    path = output / "runs/a/artifacts/last.usdz"
    path.parent.mkdir(parents=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("scene.usda", "synthetic")
    frame = output / "smoke/front.png"
    frame.parent.mkdir()
    image = Image.new("RGB", (8, 4))
    image.putpixel((2, 1), (8, 16, 255))
    image.save(frame)
    return {"steps": recipe["iterations"]}


class FitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryWorkspace()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "train"
        self.recipe = resolve_recipe({"iterations": 120})

    def test_success_requires_subsequent_reader(self):
        result = fit({}, self.recipe, self.root, backend=simulate)
        self.assertEqual(result["status"], "pending_reader")
        self.assertEqual(result["steps"], 120)
        self.assertTrue(Path(result["smoke"]).is_file())
        self.assertTrue(Path(result["usdz"]).is_file())
        self.assertIsNone(result["lpips"])
        with self.assertRaises(FileExistsError):
            fit({}, self.recipe, self.root, backend=simulate)

    def test_failure_is_propagated(self):
        def failed(*args):
            raise RuntimeError("backend aborted")

        with self.assertRaisesRegex(RuntimeError, "backend aborted"):
            fit({}, self.recipe, self.root, backend=failed)
        self.assertFalse((self.root / "fit.json").exists())

    def test_invalid_outputs(self):
        for failure in ("short", "extra", "missing", "uniform", "corrupt"):

            def backend(inputs, recipe, output, failure=failure):
                result = simulate(inputs, recipe, output)
                if failure == "short":
                    result["steps"] -= 1
                elif failure == "extra":
                    path = output / "runs/b/artifacts/last.usdz"
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"old")
                elif failure == "missing":
                    (output / "runs/a/artifacts/last.usdz").unlink()
                elif failure == "uniform":
                    Image.new("RGB", (3, 3)).save(output / "smoke/front.png")
                elif failure == "corrupt":
                    (output / "runs/a/artifacts/last.usdz").write_bytes(b"bad")
                return result

            with self.subTest(failure=failure), self.assertRaises(RuntimeError):
                fit({}, self.recipe, self.root / failure, backend=backend)
            self.assertFalse((self.root / failure / "fit.json").exists())

    def test_sanity_before_device_access(self):
        with patch("alpasim_pipeline.training.nurec.run_nurec") as run:
            with self.assertRaisesRegex(ValueError, "Missing training inputs"):
                fit({}, self.recipe, self.root)
            run.assert_not_called()

    def test_timing_compatibility(self):
        self.assertEqual(exposure_interval(10, 10, 10, 50), (10, 11))
        self.assertEqual(exposure_interval(15, 15, 10, 50), (14, 15))
        self.assertEqual(exposure_interval(50, 50, 10, 50), (49, 50))
        self.assertEqual(exposure_interval(20, 25, 10, 50), (20, 25))
        for window in ((10, 10, 10, 10), (14, 12, 10, 50), (50, 51, 10, 50)):
            with self.assertRaises(ValueError):
                exposure_interval(*window)
