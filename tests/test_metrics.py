"""Check native image measurements and arithmetic averaging of per-frame PSNR."""

import json
import math
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from tests.fixtures import TemporaryWorkspace, write_json
from tool.evaluate import evaluate, score, sha256

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Requires CPU image processing dependencies")
class MetricsTests(unittest.TestCase):
    def setUp(self):
        threads = cv.getNumThreads()
        self.addCleanup(cv.setNumThreads, threads)
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.json"
        self.index = self.root / "replay.json"

    def test_exact_match_and_known_color_difference(self):
        # One valid SSIM window at this minimum image size.
        ref = np.zeros((11, 11, 3), np.uint8)
        exact = score(ref, ref.copy())
        self.assertTrue(exact["identical"])
        self.assertIsNone(exact["psnr_db"])
        self.assertAlmostEqual(exact["ssim_y"], 1.0, places=6)
        bright = np.full_like(ref, 255)
        # For two constant patches the structure term is one and only
        # the luminance term remains, subject to float32 convolution error.
        report = score(ref, bright)
        self.assertAlmostEqual(report["psnr_db"], 0.0)
        self.assertAlmostEqual(report["ssim_y"], 0.01**2 / (1 + 0.01**2), delta=1e-7)
        single_channel = ref.copy()
        single_channel[:, :, 2] = 255
        self.assertAlmostEqual(score(ref, single_channel)["psnr_db"], 10 * math.log10(3))

    def test_texture_and_unsupported_shapes(self):
        image = np.random.default_rng(18).integers(0, 256, (40, 48, 3), dtype=np.uint8)
        exact = score(image, image)
        self.assertAlmostEqual(exact["ssim_y"], 1.0, places=6)
        self.assertGreater(exact["mean_sobel_ref"], 0)
        blurred = cv.GaussianBlur(image, (7, 7), 1.5)
        report = score(image, blurred)
        self.assertLess(report["ssim_y"], 1)
        self.assertLess(report["mean_sobel_render"], report["mean_sobel_ref"])
        for invalid in (image[:8], image[..., 0], image.astype(np.float32)):
            with self.assertRaises(ValueError):
                score(invalid, invalid)
        with self.assertRaises(ValueError):
            score(image, image[:, 1:])

    def recordings(self, deltas):
        rows, frames = [], []
        for i, delta in enumerate(deltas):
            jpg = self.root / f"ref_{i}.jpg"
            png = self.root / f"render_{i}.png"
            self.assertTrue(cv.imwrite(str(jpg), np.full((24, 32, 3), 40, np.uint8)))
            rgba = np.full((24, 32, 4), 40 + delta, np.uint8)
            rgba[:, :, 3] = 255
            self.assertTrue(cv.imwrite(str(png), rgba))
            stamp = 500 + i * 100_000
            rows.append(
                {
                    "name": "camera_front",
                    "frame": i,
                    "source_frame": 20 + i,
                    "timestamp_us": stamp,
                    "height": 24,
                    "width": 32,
                    "path": jpg.name,
                    "sha256": sha256(jpg),
                }
            )
            frames.append(
                {
                    "camera": "camera_front",
                    "frame": i,
                    "start_us": stamp,
                    "end_us": stamp + 1,
                    "path": png.name,
                }
            )
        write_json(self.manifest, {"sequence_id": "sample", "rows": rows})
        write_json(self.index, {"sequence_id": "sample", "frames": frames})

    def test_decoded_jpeg_and_png_average_db_per_frame(self):
        self.recordings([1, 10])
        result = evaluate(self.manifest, self.index, self.root / "out", workers=1)
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched"], 2)
        expected = 20 * math.log10(255) - 10
        for name in ("camera_front", "all"):
            self.assertAlmostEqual(result["summary"][name]["psnr_db"], expected, places=6)
            self.assertEqual(result["summary"][name]["n"], 2)

    def test_positive_infinity_is_explicit_in_json(self):
        self.recordings([0, 10])
        evaluate(self.manifest, self.index, self.root / "out", workers=1)
        raw = (self.root / "out/quality.json").read_text()
        self.assertNotIn("Infinity", raw)
        result = json.loads(raw)
        self.assertTrue(result["passed"])
        self.assertEqual(result["summary"]["all"]["identical"], 1)
        self.assertIsNone(result["summary"]["all"]["psnr_db"])
        self.assertIsNone(result["summary"]["all"]["sobel_ratio"])

    def test_dimension_digest_and_decode_failures_do_not_enter_average(self):
        self.recordings([1, 2, 3, 4])
        self.assertTrue(cv.imwrite(str(self.root / "render_0.png"), np.ones((22, 32, 3), np.uint8)))
        (self.root / "ref_1.jpg").write_bytes(b"changed")
        (self.root / "render_2.png").write_bytes(b"not a PNG")
        result = evaluate(self.manifest, self.index, self.root / "out", workers=2)
        self.assertFalse(result["passed"])
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["summary"]["all"]["n"], 1)
        self.assertEqual(result["frames"][0]["source_frame"], 23)
        self.assertEqual(
            {e["reason"] for e in result["errors"]},
            {"shape_mismatch", "reference_hash_mismatch", "invalid_image"},
        )

    def test_standalone_command_and_output_guards(self):
        self.recordings([1, 10])
        executable = self.root / "evaluate.py"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "tool/evaluate.py", executable)
        # Keep results in the test directory's lifecycle, outside both input trees.
        inputs = self.root / "inputs"
        inputs.mkdir()
        for p in self.root.iterdir():
            if p.is_file() and p != executable:
                p.rename(inputs / p.name)
        destination = self.root / "results"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)

        def run(output, expected, isolated=False):
            # The development interpreter may have an installed copy. Block
            # its imports even when a globally installed wheel is present.
            command = [sys.executable, "-I", "-B"]
            if isolated:
                command.extend(
                    [
                        "-c",
                        (
                            "import runpy,sys; sys.modules['alpasim_pipeline']=None; "
                            "del sys.argv[0]; runpy.run_path(sys.argv[0],run_name='__main__')"
                        ),
                    ]
                )
            command.extend(
                [
                    "evaluate.py",
                    "--manifest",
                    "inputs/manifest.json",
                    "--replay",
                    "inputs/replay.json",
                    "--workers",
                    "1",
                    "--output",
                    str(output),
                ]
            )
            result = subprocess.run(
                command,
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assertNotIn("Traceback", result.stderr)

        run(destination, 0, isolated=True)
        report = (destination / "quality.json").read_text()
        self.assertNotIn(str(self.root), report)
        self.assertEqual(json.loads(report)["matched"], 2)
        self.assertEqual(
            json.loads((destination / "status.json").read_text())["status"], "complete"
        )
        run(destination, 2)
        self.assertEqual((destination / "quality.json").read_text(), report)
        run(inputs / "invalid", 2)
        self.assertFalse((inputs / "invalid").exists())
        (inputs / "render_1.png").unlink()
        failed = self.root / "incomplete"
        run(failed, 1)
        self.assertFalse(json.loads((failed / "quality.json").read_text())["passed"])
        self.assertEqual(json.loads((failed / "status.json").read_text())["status"], "failed")
