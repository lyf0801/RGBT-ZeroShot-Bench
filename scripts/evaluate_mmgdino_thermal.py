#!/usr/bin/env python3
"""Thermal zero-shot evaluation retaining the RGB MM-Grounding-DINO REC forward."""
import argparse
import hashlib
import json
import os
import sys
import time
import fcntl
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'adapters/mmgdino'
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/mmgdino-runtime"), str(SOURCE), str(ROOT / "scripts")]

from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32

DATA_ROOT = ROOT.parent / "dataset_and_pretrain_model/datasets/VG"
from mmgdino_thermal_pixels import thermal_png, resolve_image
IMAGE_ROOT = DATA_ROOT / "image_data"
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
VARIANTS = {
    "swin-b": {
        "config": SOURCE / "configs/mm_grounding_dino/grounding_dino_swin-b_pretrain_obj365_goldg_v3det.py",
        "checkpoint": ROOT / "checkpoints/grounding_dino_swin-b_pretrain_obj365_goldg_v3det-f83eef00.pth",
        "official_url": "https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-b_pretrain_obj365_goldg_v3det/grounding_dino_swin-b_pretrain_obj365_goldg_v3de-f83eef00.pth",
        "sha256_prefix": "f83eef00",
        "pretraining": "Objects365 + GoldG + V3Det; released zero-shot checkpoint",
    },
    "swin-l": {
        "config": SOURCE / "configs/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg.py",
        "checkpoint": ROOT / "checkpoints/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth",
        "official_url": "https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth",
        "sha256_prefix": "34dcdc53",
        "pretraining": "Objects365 v2 + OpenImages V6 + GoldG; released zero-shot checkpoint",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gt_xyxy(record):
    x, y, w, h = (float(value) for value in record[2])
    return [x, y, x + w, y + h]


def clipped_box(box, width, height):
    if box is None or len(box) != 4:
        return None
    x1 = min(max(float(box[0]), 0.0), float(width))
    y1 = min(max(float(box[1]), 0.0), float(height))
    x2 = min(max(float(box[2]), 0.0), float(width))
    y2 = min(max(float(box[3]), 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def load_model(variant, device):
    from mmdet.apis import init_detector
    from mmdet.utils import get_test_pipeline_cfg
    from mmcv.transforms import Compose
    from mmengine.config import Config

    spec = VARIANTS[variant]
    checkpoint = spec["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing released checkpoint: {checkpoint}; run scripts/download_mmgdino_checkpoints.py")
    digest = sha256(checkpoint)
    if not digest.startswith(spec["sha256_prefix"]):
        raise RuntimeError(f"Checkpoint hash mismatch: {checkpoint} sha256={digest}")
    cfg = Config.fromfile(str(spec["config"]))
    cfg.model.language_model.name = str(ROOT / "checkpoints/bert-base-uncased")
    # The released full detector checkpoint replaces all backbone initialization weights.
    cfg.model.backbone.init_cfg = None
    model = init_detector(cfg, str(checkpoint), device=device)
    model.eval()
    pipeline_cfg = [transform for transform in get_test_pipeline_cfg(cfg)
                    if transform.get("type") != "LoadAnnotations"]
    return model, Compose(pipeline_cfg), digest


def infer_referring_expression(model, pipeline, image_path, phrase):
    """Run the official detection pipeline in MM-GDINO's REC mode."""
    data = pipeline({
        "img_path": str(image_path),
        "img_id": 0,
        "text": str(phrase).replace("\n", " ").strip(),
        "custom_entities": False,
        "tokens_positive": -1,
    })
    data["inputs"] = [data["inputs"]]
    data["data_samples"] = [data["data_samples"]]
    with torch.inference_mode():
        return model.test_step(data)[0]


def evaluate(args):
    variant = args.variant
    spec = VARIANTS[variant]
    output = args.output.resolve()
    if output.is_relative_to((ROOT / "runs/custom_official_rgb").resolve()):
        raise ValueError("RGB output protected")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = output / "protocol.json"
    manifest = {
        "method": f"MM-Grounding-DINO {variant}",
        "architecture": "official MMDetection MM-Grounding-DINO",
        "config": str(spec["config"].resolve()),
        "checkpoint": str(spec["checkpoint"].resolve()),
        "checkpoint_sha256": args.checkpoint_sha256,
        "official_checkpoint_url": spec["official_url"],
        "pretraining": spec["pretraining"],
        "input": "T only; original uint8 first thermal channel repeated3, lossless PNG; unchanged official RGB MMDetection test pipeline",
        "thermal_source_sha256": sha256(__file__),
        "thermal_helper_sha256": sha256(ROOT / 'scripts/mmgdino_thermal_pixels.py'),
        "rgb_evaluator_sha256": sha256(ROOT / 'scripts/evaluate_mmgdino.py'),
        "language_encoder": str((ROOT / "checkpoints/bert-base-uncased").resolve()),
        "prediction": "official MM-GDINO REC mode (tokens_positive=-1), single highest-score box; no GT-based selection or filtering",
        "precision": "official MMDetection config, FP32 model weights; autocast only if enabled by config",
        "datasets": args.datasets,
        "splits": args.splits,
        "limit": args.limit,
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for key in ("method", "config", "checkpoint_sha256", "input", "prediction", "datasets", "splits", "limit", "thermal_source_sha256", "thermal_helper_sha256", "rgb_evaluator_sha256"):
            if previous.get(key) != manifest.get(key):
                raise ValueError(f"Existing run protocol differs at {key}: {manifest_path}")
    else:
        atomic_json(manifest_path, manifest)

    plans = []
    for dataset in args.datasets:
        for split in args.splits:
            records = torch.load(split_path(DATA_ROOT / "ref_data_shuffled", dataset, split),
                                 map_location="cpu", weights_only=False)
            if args.limit is not None:
                records = records[:args.limit]
            expected = [{"index": i, "filename": str(record[0]), "caption": str(record[3]),
                         "gt_xyxy": gt_xyxy(record)} for i, record in enumerate(records)]
            for row in expected:
                image = resolve_image(IMAGE_ROOT, row["filename"])
                if not image.is_file():
                    raise FileNotFoundError(image)
            path = output / dataset / f"{split}_predictions.jsonl"
            temporary = path.with_suffix(path.suffix + ".tmp")
            saved_path = path if path.exists() else temporary
            rows = read_rows(saved_path, repair_tail=(saved_path == temporary))
            validate_prefix(rows, expected, ("index", "filename", "caption", "gt_xyxy"), saved_path)
            if any(row.get('modality') != 'T' or 'thermal_pixels_sha256' not in row for row in rows):
                raise ValueError(f'Non-thermal rows in {saved_path}')
            for row in rows:
                if abs(box_iou_float32(row['pred_xyxy'], row['gt_xyxy']) - row['iou']) > 1e-6:
                    raise ValueError(f'Cached IoU mismatch in {saved_path}')
            if any("pred_xyxy" not in row or "iou" not in row for row in rows):
                raise ValueError(f"Incomplete prediction rows in {saved_path}")
            if path.exists() and len(rows) != len(expected):
                raise ValueError(f"Finalized split has {len(rows)}/{len(expected)} rows: {path}")
            plans.append((dataset, split, records, expected, path, temporary, rows))

    print(f"Preflight passed: {variant}, {len(plans)} splits, {sum(len(x[2]) for x in plans)} records", flush=True)
    if args.check_only:
        return
    if any(len(x[-1]) != len(x[2]) for x in plans):
        model, pipeline, digest = load_model(variant, args.device)
    else:
        digest = args.checkpoint_sha256
    if digest != args.checkpoint_sha256:
        raise RuntimeError("Checkpoint changed after protocol creation")
    metrics = {}
    for dataset, split, records, expected, path, temporary, rows in plans:
        if len(rows) == len(records):
            if temporary.exists() and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary.replace(path)
            elif not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            metrics.setdefault(dataset, {})[split] = summarize(rows)
            print(f"Skipping complete {dataset}/{split}: {metrics[dataset][split]}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        correct50 = sum(row["iou"] >= .5 for row in rows)
        correct70 = sum(row["iou"] >= .7 for row in rows)
        invalid = sum(row["pred_xyxy"] is None for row in rows)
        start = len(rows)
        started = time.time()
        print(f"Resuming {dataset}/{split}: {start}/{len(records)}", flush=True)
        with temporary.open("a", encoding="utf-8") as stream:
            for index in range(start, len(records)):
                record = records[index]
                filename, meta, _, phrase = record[:4]
                image_path, pixel_sha = thermal_png(resolve_image(IMAGE_ROOT, str(filename)))
                from PIL import Image
                with Image.open(image_path) as source_image:
                    image_width, image_height = source_image.size
                result = infer_referring_expression(model, pipeline, image_path, phrase)
                instances = result.pred_instances
                pred = None
                score = None
                if len(instances) > 0:
                    top = int(instances.scores.argmax().item())
                    raw = instances.bboxes[top].detach().float().cpu().tolist()
                    score = float(instances.scores[top].detach().float().cpu().item())
                    width = int(meta["width"]) if isinstance(meta, dict) and "width" in meta else image_width
                    height = int(meta["height"]) if isinstance(meta, dict) and "height" in meta else image_height
                    pred = clipped_box(raw, width, height)
                gt = expected[index]["gt_xyxy"]
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                row = dict(expected[index], pred_xyxy=pred, score=score, iou=iou, modality='T', thermal_pixels_sha256=pixel_sha)
                append_row(stream, row)
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(pred is None)
                if (index + 1) % args.log_interval == 0 or index + 1 == len(records):
                    count = index + 1
                    print(f"{dataset}/{split} {count}/{len(records)} Acc50={100*correct50/count:.2f} Acc70={100*correct70/count:.2f} invalid={invalid} elapsed={time.time()-started:.1f}s", flush=True)
        temporary.replace(path)
        saved_rows = read_rows(path)
        metrics.setdefault(dataset, {})[split] = summarize(saved_rows)
        atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "metrics.json", metrics)
    print(f"Completed {variant}: {output}", flush=True)


def summarize(rows):
    count = len(rows)
    return {
        "n": count,
        "correct50": sum(row["iou"] >= .5 for row in rows),
        "correct70": sum(row["iou"] >= .7 for row in rows),
        "acc50": sum(row["iou"] >= .5 for row in rows) / max(count, 1),
        "acc70": sum(row["iou"] >= .7 for row in rows) / max(count, 1),
        "invalid": sum(row["pred_xyxy"] is None for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--checkpoint-sha256", default="")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.log_interval < 1:
        parser.error("--log-interval must be positive")
    spec = VARIANTS[args.variant]
    if not args.checkpoint_sha256 and spec["checkpoint"].is_file():
        args.checkpoint_sha256 = sha256(spec["checkpoint"])
    if not args.checkpoint_sha256:
        parser.error("Checkpoint is missing; run scripts/download_mmgdino_checkpoints.py first")
    evaluate(args)


if __name__ == "__main__":
    main()
