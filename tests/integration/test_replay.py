"""Index synthetic native replay output and independently decode its MP4."""

import os
import unittest
from pathlib import Path

from alpasim_pipeline.config.environment import load_environment
from alpasim_pipeline.pipeline.artifacts import sha256
from alpasim_pipeline.simulation.reader import verify
from alpasim_pipeline.simulation.replay import collect_frames, index_replay
from alpasim_pipeline.simulation.video import make_video
from tests.fixtures import TemporaryWorkspace, write_json
from tool.evaluate import pair_frames

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    np = None


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryWorkspace()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.camera = "camera_front"
        self.folder = self.root / "color" / self.camera
        self.folder.mkdir(parents=True)
        self.clock = self.folder / "timestamps.json"
        self.reader = {
            "reader_passed": True,
            "frame_counts": {self.camera: 3},
            "scene_id": "example",
            "sha256": "abc",
        }
        self.samples = [
            {
                "source_frame_idx": i,
                "frame_start_timestamp_us": 1_000_000 + i * 100_000,
                "frame_end_timestamp_us": 1_000_001 + i * 100_000,
                "file_name": f"image_{i}.png",
            }
            for i in range(3)
        ]
        for row in self.samples:
            (self.folder / row["file_name"]).touch()
        write_json(self.clock, self.samples)

    def test_reject_bad_reader_and_missing_or_repeated_ordinals(self):
        with self.assertRaisesRegex(ValueError, "reader"):
            index_replay(self.root, {**self.reader, "reader_passed": False})
        with self.assertRaisesRegex(ValueError, "Expected"):
            collect_frames(self.root, ["camera_left"])
        for rows in (self.samples[1:], self.samples + [self.samples[0]]):
            write_json(self.clock, rows)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                index_replay(self.root, self.reader)
        self.assertFalse((self.root / "replay.json").exists())

    def test_malformed_time_missing_frame_and_path_escape(self):
        for change in (
            {"frame_start_timestamp_us": 1_000_000},
            {"frame_end_timestamp_us": 1_099_999},
            {"file_name": "absent.png"},
            {"file_name": "../escape.png"},
            {"file_name": "image_0.png"},
            {"frame_end_timestamp_us": 1_100_002},
        ):
            with self.subTest(change=change):
                write_json(
                    self.clock, [self.samples[0], {**self.samples[1], **change}, self.samples[2]]
                )
                with self.assertRaises(ValueError):
                    index_replay(self.root, self.reader)
                self.assertFalse((self.root / "replay.json").exists())

    @unittest.skipIf(np is None, "Requires CPU image processing dependencies")
    def test_native_pairing_and_sorted_mp4_decode(self):
        refs = []
        for i, level in enumerate((20, 110, 220)):
            image = np.full((48, 64, 3), level, np.uint8)
            self.assertTrue(cv.imwrite(str(self.folder / self.samples[i]["file_name"]), image))
            ref = self.root / f"input_{i}.jpg"
            self.assertTrue(cv.imwrite(str(ref), image))
            refs.append(
                {
                    "path": ref.name,
                    "sha256": sha256(ref),
                    "width": 64,
                    "height": 48,
                    "timestamp_us": self.samples[i]["frame_start_timestamp_us"],
                    "name": self.camera,
                    "frame": i,
                    "source_frame": i + 60,
                }
            )
        write_json(self.clock, self.samples[::-1])
        manifest = self.root / "manifest.json"
        write_json(manifest, {"sequence_id": "example", "rows": refs})
        before = pair_frames(manifest, self.root)
        self.assertEqual([p["source_frame"] for p in before["pairs"]], [60, 61, 62])
        replay = index_replay(self.root, self.reader)
        self.assertEqual(replay["artifact_sha256"], self.reader["sha256"])
        self.assertEqual(pair_frames(manifest, self.root), before)
        movie = self.root / "front.mp4"
        result = make_video(replay, self.root, movie)
        self.assertAlmostEqual(result["fps"], 10)
        self.assertAlmostEqual(result["duration_s"], 0.3)
        self.assertEqual(result["frames"], 3)
        cap = cv.VideoCapture(str(movie))
        try:
            for expected in (20, 110, 220):
                ok, frame = cap.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (48, 64, 3))
                self.assertAlmostEqual(float(frame.mean()), expected, delta=10)
            self.assertFalse(cap.read()[0])
        finally:
            cap.release()
        with self.assertRaises(FileExistsError):
            make_video(replay, self.root, movie)

    @unittest.skipIf(np is None, "Requires CPU image processing dependencies")
    def test_video_rejects_bad_intervals_and_rate(self):
        frames = collect_frames(self.root)
        with self.assertRaisesRegex(ValueError, "rate"):
            make_video({"frames": frames}, self.root, self.root / "bad.mp4", fps=0)
        frames[1]["start_us"] = frames[0]["start_us"]
        with self.assertRaisesRegex(ValueError, "timestamps"):
            make_video({"frames": frames}, self.root, self.root / "bad.mp4")
        self.assertFalse((self.root / "bad.mp4").exists())

    @unittest.skipUnless(
        os.getenv("LINGXI_TEST_USDZ") and os.getenv("LINGXI_TEST_ENV"),
        "Set LINGXI_TEST_USDZ and LINGXI_TEST_ENV for the AlpaSim CPU reader",
    )
    def test_archived_usdz_with_alpasim_reader(self):
        artifact = Path(os.environ["LINGXI_TEST_USDZ"])
        environment = load_environment(os.environ["LINGXI_TEST_ENV"])
        report = verify(artifact, self.root / "verified", environment)
        self.assertTrue(report["reader_passed"])
        self.assertEqual(report["sha256"], sha256(artifact))
        self.assertTrue(report["frame_counts"])
        self.assertEqual(set(report["first_frame_end_us"]), set(report["frame_counts"]))
        start, stop = report["trajectory_us"]
        for end in report["first_frame_end_us"].values():
            self.assertTrue(start < end <= stop)
        self.assertGreater(report["provider_poses"], 0)
