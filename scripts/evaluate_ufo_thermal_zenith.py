#!/usr/bin/env python3
"""Resumable thermal-only zero-shot evaluation for official UFO-InternVL2.5-8B-REC-ft."""
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
from ufo_integrity_zenith import REPO as MODEL_REPO, REVISION as MODEL_REVISION, verify


from ufo_thermal_pixels_zenith import resolve_image, thermal_png


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/ufo-internvl25-rec")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error("invalid shard id/count")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    torch.manual_seed(2026)
    integrity = verify(args.model, ROOT)

    plans, annotation_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            total = len(records)
            if args.limit:
                records = records[:args.limit]
            records = records[args.shard_id::args.num_shards]
            for record in records:
                path = resolve_image(args.data_root, record[0])
                if not path.is_file():
                    raise FileNotFoundError(path)
                if not str(record[3]).strip():
                    raise ValueError(f"Empty referring expression in {annotation}")
            annotation_hashes[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, total))
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records", flush=True)
    if args.check_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output exists: {args.output}; use --resume")
    lock = (args.output / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import importlib.metadata
    runtime_path = ROOT / "scripts/ufo_runtime_zenith.py"
    settings = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, integrity=integrity,
        author_inference_source="vendor/UFO_zenith/mmdet/models/detectors/ufo_internvl.py",
        author_source_sha256=sha256(ROOT / "vendor/UFO_zenith/mmdet/models/detectors/ufo_internvl.py"),
        category="specialist visual grounding/perception MLLM; 2025 UFO-InternVL2.5-8B-REC-ft",
        modality="T: stored uint8 first thermal channel repeated three times; original resolution; expression only; no RGB or GT input",
        thermal_adapter_sha256=sha256(ROOT / "scripts/ufo_thermal_pixels_zenith.py"),
        thermal_loader_sha256=sha256(ROOT / "scripts/realvlgr1_thermal_pixels.py"),
        preprocessing="official REC-ft test pipeline: original-size lossless thermal repeat3 PNG -> BGR loader -> bicubic Pillow 896x896 -> BGR-to-RGB -> four 448 tiles -> ImageNet normalization; no external resize",
        prompt="official UFOInternVLGroundHead inference template and CleanCaption; Where can we locate {class_name} in the image?",
        decoding=dict(backend="official UFO MMDetection", parameters="FP32", autocast="BF16 on supported CUDA GPUs, else FP32 (author code)", attention="eager custom bidirectional visual mask; memory-efficient SDP", greedy=True, max_new_tokens=30, use_cache=True),
        selection="official single REC box: native cxcywh integer bins/896 -> xyxy -> clamp -> original-image scale; no GT selection",
        parser_boundary="unmodified UFOInternVLGroundHead._predict_single; invalid or zero-area native output counted as failure; no masks",
        environment_boundary="isolated Transformers4.37.2/PEFT0.4.0 overlay; existing read-only Torch2.1.2 CUDA12.1 and MMCV2.1 compiled runtime (author suggests Torch2.1.0 CUDA11.8); author-provided InternVL LoRA wrapper",
        versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "peft", "mmcv", "mmengine", "accelerate", "safetensors", "Pillow")},
        annotations=annotation_hashes, evaluator_sha256=sha256(Path(__file__).resolve()),
        runtime_sha256=sha256(runtime_path), limit=args.limit, num_shards=args.num_shards, shard_id=args.shard_id,
        seed=2026, metric="continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7")
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        if old != settings:
            raise ValueError("Protocol mismatch; resume only with identical inputs")
    else:
        atomic_json(protocol_path, settings)

    runtime = None
    metrics_path = args.output / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for dataset, split, records, full_n in plans:
        pred_path = args.output / dataset / f"{split}_predictions.jsonl"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        cached = read_rows(pred_path, repair_tail=True)
        if len(cached) > len(records):
            raise ValueError(f"Too many cached predictions in {pred_path}")
        n = c50 = c70 = invalid = multiple = 0
        iou_sum = 0.0
        for i, row in enumerate(cached):
            record = records[i]
            gt = gt_box(record)
            if row.get("index") != i * args.num_shards + args.shard_id or row.get("filename") != record[0] or row.get("caption") != str(record[3]) or row.get("gt_xyxy") != gt:
                raise ValueError(f"Resume identity mismatch at {pred_path}:{i}")
            if row.get("modality") != "T" or row.get("thermal_pixels_sha256") != thermal_png(resolve_image(args.data_root, record[0]))[1]:
                raise ValueError(f"Resume thermal pixel mismatch at {pred_path}:{i}")
            pred = row.get("pred_xyxy")
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou - row["iou"]) > 1e-6:
                raise ValueError(f"Resume IoU mismatch at {pred_path}:{i}")
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from ufo_runtime_zenith import Runtime
            runtime = Runtime(args.model, args.device, ROOT, args.output)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            print("Strict UFO REC-ft checkpoint loading passed", flush=True)
        print(f"{dataset}/{split}: resuming {n}/{len(records)}", flush=True)
        started = time.perf_counter()
        with pred_path.open("a", encoding="utf-8") as stream:
            for i in range(n, len(records)):
                record = records[i]
                path = resolve_image(args.data_root, record[0])
                with Image.open(path) as image:
                    width, height = image.size
                thermal_path, digest = thermal_png(path)
                result = runtime(thermal_path, str(record[3]))
                gt = gt_box(record)
                iou = box_iou_float32(result["pred_xyxy"], gt) if result["pred_xyxy"] else 0.0
                append_row(stream, dict(index=i * args.num_shards + args.shard_id, filename=record[0],
                    caption=str(record[3]), modality="T", thermal_pixels_sha256=digest, width=width, height=height, gt_xyxy=gt, iou=iou, **result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(result["pred_xyxy"] is None); multiple += int(len(result["candidate_boxes"]) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f"{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            shard_complete=n == len(records), correct50=c50, correct70=c70, invalid=invalid,
            multiple_box_responses=multiple, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
