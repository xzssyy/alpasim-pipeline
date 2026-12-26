"""Exercise CPU input production and reject mismatched stage artifacts."""

from __future__ import annotations

import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alpasim_pipeline.data import fusion, segmentation
from alpasim_pipeline.data.inputs import (
    digest,
    load_labels,
    point_cloud_provider,
    prepared,
    validate_inputs,
    write_report,
)
from tests.fixtures import TemporaryWorkspace

try:
    import cv2
    import numpy as np
except ImportError:
    np = None


class RoutingTests(unittest.TestCase):
    def test_tail_batch_and_camera_order(self):
        rows = [{"name": name} for _ in range(5) for name in ("left", "front")]
        self.assertEqual(
            list(segmentation.batches(rows, 3)), [[0, 2, 4], [6, 8], [1, 3, 5], [7, 9]]
        )
        with self.assertRaises(ValueError):
            list(segmentation.batches(rows, 0))

    def test_visual_only_provider(self):
        self.assertIs(point_cloud_provider("visual"), fusion)
        for source in ("external", "lidar"):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                point_cloud_provider(source)


@unittest.skipIf(
    np is None or find_spec("PIL") is None, "Requires the CPU image processing dependencies"
)
class InputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryWorkspace()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.json"
        self.labels = self.root / "labels.npy"
        self.ncore = self.root / "ncore"
        self.seq = "example"

    def scene(self, cameras=("camera_front",)):
        # Frontoparallel texture 10 m away, translated 3 px per exposure by
        # a camera moving 25 cm per frame with a 120 px focal length.
        ids = {f"raw{i}": name for i, name in enumerate(cameras)}
        rows = []
        texture = np.random.default_rng(7).integers(0, 256, (192, 272), dtype=np.uint8)
        for frame in range(3):
            for i, (raw, name) in enumerate(ids.items()):
                h, w = 144 + i * 8, 240 + i * 4
                crop = texture[:h, frame * 3 : frame * 3 + w]
                image = self.root / f"{frame}_{i}.jpg"
                self.assertTrue(cv2.imwrite(str(image), crop))
                pose = np.eye(4)
                pose[0, 3] = frame * 0.25
                rows.append(
                    {
                        "frame": frame,
                        "timestamp_us": 100_000 * (frame + 1) + i,
                        "camera": raw,
                        "name": name,
                        "width": w,
                        "height": h,
                        "K": [[120, 0, w / 2], [0, 120, h / 2], [0, 0, 1]],
                        "c2w": pose.tolist(),
                        "path": image.name,
                        "sha256": digest(image),
                    }
                )
        self.manifest.write_text(
            json.dumps({"sequence_id": self.seq, "camera_ids": ids, "rows": rows})
        )
        return prepared(self.manifest)

    def annotate(self, rows, source):
        segmentation._infer(rows, self.labels, 2, lambda x: np.zeros(x.shape[:3], np.uint8))
        return write_report(
            self.root / "inference.json",
            {
                **source,
                "labels_sha256": digest(self.labels),
                "model": "test",
                "weights_sha256": "test",
                "classes": ["road", *[str(i) for i in range(1, 19)]],
            },
        )

    def test_shape_aware_inference_and_reordered_views(self):
        rows, source = self.scene(("camera_front", "camera_left", "camera_right"))
        self.annotate(rows, source)
        masks, _ = load_labels(self.labels, rows, source)
        self.assertEqual(masks.shape, (9, 160, 248))
        data = json.loads(self.manifest.read_bytes())
        data["rows"][0], data["rows"][1] = data["rows"][1], data["rows"][0]
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "camera or frame"):
            prepared(self.manifest)

    def test_content_and_label_fingerprints(self):
        rows, source = self.scene()
        self.annotate(rows, source)
        self.labels.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "labels_sha256"):
            load_labels(self.labels, rows, source)
        Path(rows[0]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepared(self.manifest)

    def test_shard_reads_every_camera_time_and_detects_wrong_pixels(self):
        rows, source = self.scene(("camera_front", "camera_left", "camera_right"))
        meta = self.annotate(rows, source)
        masks = np.load(self.labels)
        values = {}

        class Writer:
            def __init__(self, *args):
                pass

            def store_semantic_meta(self, *args):
                pass

            def store_semantic_segmentation(self, camera, stamp, image, encoding):
                values[camera, stamp] = np.array(image)

            def finalize(self):
                pass

        class Reader:
            corrupt = False

            def __init__(self, *args):
                pass

            def get_semantic_segmentation(self, camera, stamp):
                return values[camera, stamp] + int(self.corrupt)

        fake = {
            "nurec.datasets.labels_utils": SimpleNamespace(
                trainId2name_cityscapes=meta["classes"], trainId2color_cityscapes=[[0, 0, 0]] * 19
            ),
            "nurec.utils.ncore_utils": SimpleNamespace(
                AuxDataWriter=Writer, AuxShardDataLoader=Reader
            ),
        }
        with patch.dict(sys.modules, fake):
            segmentation._roundtrip(self.root, self.seq, rows, masks, meta)
            self.assertEqual(len(values), len(rows))
            for row in rows:
                self.assertEqual(
                    values[row["name"], row["timestamp_us"]].shape, (row["height"], row["width"])
                )
            Reader.corrupt = True
            with self.assertRaises(AssertionError):
                segmentation._roundtrip(self.root, self.seq, rows, masks, meta)

    def test_metric_fusion_and_reject_foreign_cloud(self):
        rows, source = self.scene()
        self.annotate(rows, source)
        self.ncore.mkdir()
        meta = self.ncore / "example.ncore4.json"
        meta.write_bytes(b"{}")
        (self.ncore / "example.ncore4.zarr.itar").write_bytes(b"test")
        write_report(
            self.ncore / "verification.json",
            {
                "sequence_id": self.seq,
                "manifest_sha256": source["manifest_sha256"],
                "store_bytes": 4,
                "cameras": {"camera_front": {}},
            },
        )

        def staged(path, *args):
            shard = path / "example.aux.sseg.zarr.itar"
            shard.write_bytes(b"test shard")
            return shard

        with patch.object(segmentation, "_roundtrip", staged):
            segmentation.write_semantics(self.manifest, self.labels, self.ncore)
        cloud = self.ncore / "fusion/fused_004.ply"
        report = fusion.fuse(self.manifest, self.labels, cloud.parent, workers=1)
        self.assertGreater(report["road_points"], 10)
        payload = cloud.read_bytes().split(b"end_header\n", 1)[1]
        coords = np.frombuffer(payload, dtype=[("xyz", "<f4", 3), ("rgb_id", "u1", 4)])["xyz"]
        self.assertTrue(np.isfinite(coords).all())
        self.assertAlmostEqual(float(np.median(coords[:, 2])), 10, delta=0.3)
        inputs = {
            "manifest": self.manifest,
            "sequence_id": self.seq,
            "ncore": meta,
            "cameras": source["cameras"],
            "fused_ply": cloud,
        }
        validate_inputs(inputs)
        with self.assertRaisesRegex(ValueError, "camera order"):
            validate_inputs({**inputs, "cameras": ["wrong"]})
        cloud.write_bytes(b"foreign cloud")
        with self.assertRaisesRegex(ValueError, "ply_sha256"):
            validate_inputs(inputs)

    def test_static_gaussian_seed_and_provenance(self):
        _, source = self.scene()
        folder = self.root / "seed"
        result = fusion.fuse(self.manifest, None, folder, workers=1)
        self.assertEqual(result["voxel_m"], 0.06)
        self.assertIsNone(result["labels_sha256"])
        seed = folder / "seed.ply"
        header, body = seed.read_bytes().split(b"end_header\n", 1)
        self.assertIn(b"property float f_dc_0", header)
        self.assertNotIn(b"segment_id", header)
        values = np.frombuffer(body, dtype="<f4").reshape(-1, 14)
        self.assertEqual(len(values), result["points"])
        np.testing.assert_allclose(values[:, 6], np.log(0.35 / 0.65), rtol=1e-6)
        np.testing.assert_allclose(values[:, 10], 1)
        np.testing.assert_allclose(values[:, 11:], 0)
        self.ncore.mkdir()
        meta = self.ncore / f"{self.seq}.ncore4.json"
        store = self.ncore / f"{self.seq}.ncore4.zarr.itar"
        meta.write_text("{}")
        store.write_bytes(b"archive")
        write_report(
            self.ncore / "verification.json",
            {
                **source,
                "camera_only": True,
                "od_tracks": 0,
                "ncore_sha256": digest(meta),
                "store_sha256": digest(store),
            },
        )
        bundle = dict(
            source, ncore=str(self.ncore), manifest=str(self.manifest), seed_ply=str(seed)
        )
        validate_inputs(bundle)
        seed.write_bytes(body)
        with self.assertRaisesRegex(ValueError, "ply_sha256"):
            validate_inputs(bundle)

    def test_road_requirement_and_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "road"):
            fusion._write_ply(self.root / "bad.ply", np.ones((1, 3)), np.ones((1, 4), np.uint8))
        with self.assertRaisesRegex(ValueError, "finite"):
            fusion._write_ply(
                self.root / "bad.ply", np.full((1, 3), np.nan), np.zeros((1, 4), np.uint8)
            )
