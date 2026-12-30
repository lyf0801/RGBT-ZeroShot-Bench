#!/usr/bin/env python3
"""Frozen-feature RGB-T REC evaluation for the official UFO-InternVL2.5-8B-REC-ft model."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from ufo_integrity_zenith import REPO as MODEL_REPO, REVISION as MODEL_REVISION, verify
from ufo_thermal_pixels_zenith import resolve_image as resolve_thermal, thermal_png
from evaluate_ufo_zenith import DATASETS, SPLITS, gt_box, sha256


def resolve_rgb(data_root, filename, home):
    path = data_root / "rgbtvg/rgbtvg-images/all/rgb" / filename
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = str(home.parent) + "/"
        if target.startswith(prefix):
            relocated = home / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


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
    home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
    integrity = verify(args.model, ROOT)
    plans, annotations, image_pairs = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            all_records = torch.load(annotation, map_location="cpu", weights_only=False)
            records = all_records[:args.limit] if args.limit else all_records
            selected = records[args.shard_id::args.num_shards]
            for record in selected:
                filename = str(record[0])
                if filename not in image_pairs:
                    rgb = resolve_rgb(args.data_root, filename, home)
                    thermal = resolve_thermal(args.data_root, filename)
                    with Image.open(rgb) as image:
                        rgb_size = image.size
                    with Image.open(thermal) as image:
                        thermal_size = image.size
                    if rgb_size != thermal_size:
                        raise ValueError(f"RGB/T dimensions differ for {filename}: {rgb_size} vs {thermal_size}")
                    image_pairs[filename] = (rgb, thermal, rgb_size)
                if not str(record[3]).strip():
                    raise ValueError(f"Empty expression in {annotation}: {filename}")
            annotations[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, selected, len(all_records)))
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records, "
          f"{len(image_pairs)} paired images", flush=True)
    if args.check_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output exists: {args.output}; use --resume")
    lock = (args.output / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    runtime_path = ROOT / "scripts/ufo_rgbt_runtime_zenith.py"
    settings = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, integrity=integrity,
        author_inference_source="vendor/UFO_zenith/mmdet/models/detectors/ufo_internvl.py",
        author_source_sha256=sha256(ROOT / "vendor/UFO_zenith/mmdet/models/detectors/ufo_internvl.py"),
        category="specialist visual grounding/perception MLLM; UFO-InternVL2.5-8B-REC-ft",
        modality="RGB-T; paired original RGB and stored uint8 thermal first channel repeated to RGB; no GT input",
        fusion=dict(method="frozen raw elementwise sum; no scaling or added layer",
            location="separate official InternVL backbone.extract_feature calls after official split_image; before UFO pre_transformer and text-conditioned grounding transformer",
            branches="same frozen base and official REC-ft delta; RGB feature + thermal feature; original native language/grounding path called once",
            verification="runtime asserts exact sum reaches pre_transformer and forward_transformer"),
        preprocessing="for both branches use official REC-ft test pipeline: original image -> official BGR loader -> bicubic Pillow resize 896x896 -> CleanCaption/PackInputs; official detector split_image creates paired 448 tiles; no additional resize",
        prompt="official UFOInternVLGroundHead inference template and CleanCaption; Where can we locate {class_name} in the image?",
        decoding=dict(backend="official UFO MMDetection", parameters="FP32", autocast="BF16 on supported CUDA GPUs, else FP32 (author code)", attention="eager custom bidirectional visual mask; memory-efficient SDP", greedy=True, max_new_tokens=30, use_cache=True),
        selection="official single REC box: native cxcywh integer bins/896 -> xyxy -> clamp -> original-image scale; no GT selection",
        parser_boundary="unmodified UFOInternVLGroundHead._predict_single; invalid or zero-area native output counted as failure",
        environment_boundary="isolated Transformers4.37.2/PEFT0.4.0 overlay; read-only Torch2.1.2 CUDA12.1 and MMCV2.1 compiled runtime; author-provided InternVL LoRA wrapper",
        versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "peft", "mmcv", "mmengine", "accelerate", "safetensors", "Pillow")},
        annotations=annotations, evaluator_sha256=sha256(Path(__file__).resolve()), runtime_sha256=sha256(runtime_path),
        thermal_pixels_sha256=sha256(ROOT / "scripts/ufo_thermal_pixels_zenith.py"),
        thermal_loader_sha256=sha256(ROOT / "scripts/realvlgr1_thermal_pixels.py"),
        limit=args.limit, num_shards=args.num_shards, shard_id=args.shard_id, seed=2026,
        metric="continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7")
    protocol = args.output / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != settings:
            raise ValueError("Protocol mismatch; resume only with identical RGB-T inputs")
    else:
        atomic_json(protocol, settings)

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
            rgb, thermal, size = image_pairs[str(record[0])]
            digest = thermal_png(thermal)[1]
            gt = gt_box(record)
            if (row.get("index") != i * args.num_shards + args.shard_id or row.get("filename") != record[0]
                    or row.get("caption") != str(record[3]) or row.get("gt_xyxy") != gt
                    or row.get("thermal_pixels_sha256") != digest or row.get("modality") != "RGB-T"):
                raise ValueError(f"Cached RGB-T sample identity mismatch at {pred_path}:{i}")
            pred = row.get("pred_xyxy")
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou - row["iou"]) > 1e-6:
                raise ValueError(f"Cached IoU mismatch at {pred_path}:{i}")
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from ufo_rgbt_runtime_zenith import Runtime
            runtime = Runtime(args.model, args.device, ROOT, args.output)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            print("Strict official UFO REC-ft loading passed; RGB-T fusion hooks enabled", flush=True)
        print(f"{dataset}/{split}: resuming {n}/{len(records)}", flush=True)
        started = time.perf_counter()
        with pred_path.open("a", encoding="utf-8") as stream:
            for i in range(n, len(records)):
                record = records[i]
                rgb, thermal, (width, height) = image_pairs[str(record[0])]
                thermal_cache, digest = thermal_png(thermal)
                result = runtime(rgb, thermal_cache, str(record[3]))
                gt = gt_box(record)
                iou = box_iou_float32(result["pred_xyxy"], gt) if result["pred_xyxy"] else 0.0
                append_row(stream, dict(index=i * args.num_shards + args.shard_id, filename=record[0],
                    caption=str(record[3]), modality="RGB-T", thermal_pixels_sha256=digest,
                    width=width, height=height, gt_xyxy=gt, iou=iou, **result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(result["pred_xyxy"] is None); multiple += int(len(result["candidate_boxes"]) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f"{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} "
                          f"Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            shard_complete=n == len(records), correct50=c50, correct70=c70, invalid=invalid,
            multiple_box_responses=multiple, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
