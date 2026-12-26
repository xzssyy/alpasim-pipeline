"""Produce per-camera SegFormer labels and verify their NCore shard in separate workers."""

from __future__ import annotations

import tempfile
from pathlib import Path

from .inputs import check_report, digest, fresh, load_labels, prepared, write_report

MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
WEIGHTS_SHA256 = "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c"


def batches(rows: list[dict], batch_size: int):
    """Yield source indices so different camera sizes never share an input tensor."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be positive")
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["name"], []).append(i)
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            yield indices[start : start + batch_size]


def _infer(rows, path, batch_size, predictor):
    import numpy as np
    from PIL import Image

    # Store rows in the original frame-major order. Masks occupy the top-left
    # rectangle and only the valid height and width are exported to NCore.
    shape = (len(rows), max(r["height"] for r in rows), max(r["width"] for r in rows))
    masks = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape)
    for indices in batches(rows, batch_size):
        pixels = []
        h, w = rows[indices[0]]["height"], rows[indices[0]]["width"]
        for i in indices:
            with Image.open(rows[i]["path"]) as image:
                if image.size != (w, h):
                    raise ValueError(f"Image dimensions disagree with manifest at row {i}")
                pixels.append(np.asarray(image.convert("RGB")))
        labels = predictor(np.stack(pixels))
        if labels.shape != (len(indices), h, w) or labels.dtype != np.uint8 or labels.max() >= 19:
            raise ValueError("Predictor must return one uint8 Cityscapes mask per image")
        masks[indices, :h, :w] = labels
    masks.flush()
    del masks


def segment(manifest: Path, output: Path, weights: Path, *, batch_size=8, device="cuda") -> dict:
    """Use a local, verified checkpoint. No model download or network access."""
    rows, source = prepared(manifest)
    output, weights = Path(output), Path(weights)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    checkpoint = weights / "pytorch_model.bin"
    if digest(checkpoint) != WEIGHTS_SHA256:
        raise ValueError("Unrecognized SegFormer-B0 Cityscapes checkpoint")
    fresh(output, "labels.npy", "inference.json", "labels.partial")

    import json

    import torch
    import torch.nn.functional as F
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    config = SegformerConfig.from_pretrained(weights, local_files_only=True)
    names = [config.id2label[i] for i in range(19)]
    if len(config.id2label) != 19 or names[0] != "road":
        raise ValueError("Expected a Cityscapes model with road at class zero")
    model = SegformerForSemanticSegmentation(config)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    del state
    device = torch.device(device)
    model.eval().to(device)
    norm = json.loads((weights / "preprocessor_config.json").read_bytes())
    mean, std = [
        torch.tensor(norm[k], device=device).view(1, 3, 1, 1) for k in ("image_mean", "image_std")
    ]

    @torch.inference_mode()
    def predictor(pixels):
        image = torch.as_tensor(pixels, device=device).permute(0, 3, 1, 2).float() / 255
        image = F.interpolate(image, (576, 1024), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(pixel_values=(image - mean) / std).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite segmentation scores")
        scores = F.interpolate(
            logits.float(), pixels.shape[1:3], mode="bilinear", align_corners=False
        )
        return scores.argmax(1).byte().cpu().numpy()

    temp = output / "labels.partial"
    _infer(rows, temp, batch_size, predictor)
    temp.rename(output / "labels.npy")
    return write_report(
        output / "inference.json",
        {
            **source,
            "model": MODEL,
            "weights_sha256": WEIGHTS_SHA256,
            "classes": names,
            "config_sha256": digest(weights / "config.json"),
            "normalization_sha256": digest(weights / "preprocessor_config.json"),
            "input_wh": [1024, 576],
            "batch_size": batch_size,
            "device": str(device),
            "labels_sha256": digest(output / "labels.npy"),
        },
    )


def _roundtrip(out: Path, sequence: str, rows: list, labels, metadata: dict) -> Path:
    import numpy as np
    from nurec.datasets.labels_utils import trainId2color_cityscapes, trainId2name_cityscapes
    from nurec.utils.ncore_utils import AuxDataWriter, AuxShardDataLoader
    from PIL import Image

    names = [trainId2name_cityscapes[i] for i in range(19)]
    if names != metadata["classes"] or names[0] != "road":
        raise ValueError("SegFormer classes differ from NuRec's Cityscapes mapping")
    colors = [list(trainId2color_cityscapes[i]) for i in range(19)] + [[0, 0, 0]]
    writer = AuxDataWriter(out, sequence, sequence, 0, 1)
    for row in rows[: len(metadata["cameras"])]:
        writer.store_semantic_meta(
            row["name"],
            [row["width"], row["height"]],
            "Cityscapes",
            "SegFormer-B0",
            metadata["model"],
            names + ["egocar"],
            colors,
        )
    for i, row in enumerate(rows):
        mask = labels[i, : row["height"], : row["width"]]
        writer.store_semantic_segmentation(
            row["name"], row["timestamp_us"], Image.fromarray(mask), "png"
        )
    writer.finalize()

    loader = AuxShardDataLoader(sequence, [out / f"{sequence}.ncore4.json"])
    for i, row in enumerate(rows):
        recovered = loader.get_semantic_segmentation(row["name"], row["timestamp_us"])
        np.testing.assert_array_equal(recovered, labels[i, : row["height"], : row["width"]])
    return out / f"{sequence}.aux.sseg.zarr.itar"


def write_semantics(manifest: Path, labels: Path, ncore: Path) -> dict:
    rows, source = prepared(manifest)
    masks, metadata = load_labels(labels, rows, source)
    ncore = Path(ncore)
    seq = source["sequence_id"]
    main = ncore / f"{seq}.ncore4.json"
    store = ncore / f"{seq}.ncore4.zarr.itar"
    if not main.is_file() or not store.is_file():
        raise ValueError("Create the matching NCore sequence before adding semantic labels")
    base = check_report(
        ncore / "verification.json",
        {
            "sequence_id": seq,
            "manifest_sha256": source["manifest_sha256"],
            "store_bytes": store.stat().st_size,
        },
    )
    if list(base["cameras"]) != source["cameras"]:
        raise ValueError("Verified NCore camera order differs from the manifest")
    fresh(ncore, f"{seq}.aux.sseg.zarr.itar", "semantics.json")
    with tempfile.TemporaryDirectory(dir=ncore, prefix=".semantic-") as tmp:
        staged = _roundtrip(Path(tmp), seq, rows, masks, metadata)
        shard = ncore / staged.name
        staged.rename(shard)
    return write_report(
        ncore / "semantics.json",
        {
            **source,
            "shard_sha256": digest(shard),
            "labels_sha256": metadata["labels_sha256"],
            "ncore_sha256": digest(main),
            "store_sha256": digest(store),
            "model": metadata["model"],
            "weights_sha256": metadata["weights_sha256"],
            "verified_images": len(rows),
        },
    )
