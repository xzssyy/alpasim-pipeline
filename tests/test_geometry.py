"""Exercise the CPU preparation path with real JPEGs and synthetic sensor clocks."""

import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from tests.fixtures import TemporaryWorkspace, make_recording, write_json

HAS_GEOMETRY = all(find_spec(p) for p in ("cv2", "numpy", "scipy", "PIL"))
if HAS_GEOMETRY:
    import cv2 as cv
    import numpy as np
    from scipy.spatial.transform import Rotation

    from alpasim_pipeline.config.data import load_config
    from alpasim_pipeline.data import create_adapter
    from alpasim_pipeline.data.geometry import (
        RFU_TO_FLU,
        PoseTimeline,
        camera_to_rig,
        cuboid_to_world,
    )
    from alpasim_pipeline.data.rectify import prepare_scene, rectification_maps, scale_intrinsics
    from alpasim_pipeline.data.schema import Pose


def make_scene(base, adapter="lingxiplanner"):
    root = make_recording(base, adapter)
    calibration = root / ("Map/calib.json" if adapter == "lingxidrive" else "calib.json")
    data = json.loads(calibration.read_bytes())
    for cam in data["camera"]:
        cam["intrinsics_params"] = [100, 0, 63.5, 0, 100, 47.5, 0, 0, 1]
    write_json(calibration, data)
    for i, path in enumerate(sorted(root.rglob("*.jpg"))):
        image = np.full((96, 128, 3), [50 + i, 100, 120], np.uint8)
        if not cv.imwrite(str(path), image):
            raise OSError(path)
    profile = Path(__file__).resolve().parents[1] / "configs/config.yaml"
    config = load_config(profile, dataset=adapter, root=root, start=1)
    cameras = tuple(replace(c, width=64, height=48) for c in config.cameras[:2])
    return create_adapter(replace(config, cameras=cameras)).read_sequence(), root


@unittest.skipUnless(HAS_GEOMETRY, "Install geometry dependencies")
class GeometryTests(unittest.TestCase):
    def test_direction_and_extrinsic_roundtrip(self):
        r = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
        t = np.array([1, 2, 3])
        point = np.array([1, 3, 2])
        recovered = camera_to_rig(r, t) @ np.r_[r @ point + t, 1]
        np.testing.assert_allclose(recovered, [3, -1, 2, 1])
        np.testing.assert_allclose(RFU_TO_FLU.T @ recovered[:3], point)
        with self.assertRaises(ValueError):
            camera_to_rig(-r, t)
        box = cuboid_to_world([1, 3, 2, 4, 2, 2, 0.5], np.eye(4))
        np.testing.assert_allclose(box, [3, -1, 2, 4, 2, 2, 0, 0, -0.5])

    def test_pose_interpolation_and_coverage(self):
        poses = [Pose(10, (1, 2, 0), (0, 0, 0, 1)), Pose(20, (5, 4, 0), (0, 0, 1, 0))]
        timeline = PoseTimeline(poses, 10)
        np.testing.assert_allclose(timeline.pose_at(10), np.eye(4))
        np.testing.assert_allclose(timeline.pose_at(20)[:3, 3], [2, -4, 0])
        np.testing.assert_allclose(timeline.pose_at(15)[:3, 3], [1, -2, 0])
        np.testing.assert_allclose(
            timeline.pose_at(15)[:3, :3],
            Rotation.from_euler("z", np.pi / 2).as_matrix(),
            atol=1e-12,
        )
        for t in (9, 21):
            with self.assertRaisesRegex(ValueError, "coverage"):
                timeline.pose_at(t)
        with self.assertRaisesRegex(ValueError, "increase"):
            PoseTimeline(poses[::-1], 10)
        np.testing.assert_allclose(PoseTimeline(poses[:1], 10).pose_at(10), np.eye(4))

    def test_scaling_and_lens_projection(self):
        k = scale_intrinsics([200, 0, 127.5, 0, 180, 95.5, 0, 0, 1], (256, 192), (128, 48))
        np.testing.assert_allclose(k, [[100, 0, 63.5], [0, 45, 23.5], [0, 0, 1]])
        distortion = np.array([0.03, -0.001, 0, 0, 0, 0, 0, 0])
        output, maps = rectification_maps(k, distortion, (128, 48))
        mx, my = cv.convertMaps(*maps, cv.CV_32FC1)
        x, y = 20, 15
        ray = np.linalg.inv(output) @ [x, y, 1]
        projected = cv.projectPoints(ray.reshape(1, 3), np.zeros(3), np.zeros(3), k, distortion)[0]
        np.testing.assert_allclose([mx[y, x], my[y, x]], projected.ravel(), atol=0.016)

    def test_asynchronous_clocks_and_source_indices(self):
        with TemporaryWorkspace() as d:
            base = Path(d)
            for adapter in ("lingxidrive", "lingxiplanner"):
                scene, root = make_scene(base, adapter)
                output = base / adapter
                result = prepare_scene(scene, root, output)
                self.assertEqual(len(result["rows"]), 4)
                first, side = result["rows"][:2]
                self.assertEqual((first["frame"], first["source_frame"]), (0, 1))
                self.assertEqual(first["timestamp_us"] - side["timestamp_us"], 3000)
                self.assertAlmostEqual(first["rig2world"][0][3], 0.02)
                self.assertAlmostEqual(side["rig2world"][0][3], -0.01)
                expected = 0.02 if adapter == "lingxidrive" else 0
                self.assertAlmostEqual(result["frames"][0]["od_rig"][0][3], expected)
                self.assertFalse(Path(first["path"]).is_absolute())
                self.assertEqual(cv.imread(str(output / first["path"])).shape, (48, 64, 3))
                self.assertTrue((output / "manifest.json").is_file())
                with self.assertRaises(FileExistsError):
                    prepare_scene(scene, root, output)
                with self.assertRaises(ValueError):
                    prepare_scene(scene, root, root / "bad")

    def test_incomplete_output_is_never_published(self):
        with TemporaryWorkspace() as d:
            base = Path(d)
            scene, root = make_scene(base)
            path = root / scene.frames[-1].images["camera_left"].path
            path.write_bytes(b"not a JPEG")
            with self.assertRaises(OSError):
                prepare_scene(scene, root, base / "output")
            self.assertFalse((base / "output" / "manifest.json").exists())
