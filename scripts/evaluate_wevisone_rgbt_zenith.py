#!/usr/bin/env python3
"""Resumable WeVisOne RGB-T zero-shot REC evaluation using native visual feature sum."""
import argparse
import fcntl
import hashlib
import importlib.metadata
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
from wevisone_thermal_pixels import resolve_image as resolve_thermal, thermal_png
from wevisone_integrity_zenith import REPO as MODEL_REPO, REVISION as MODEL_REVISION, verify

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")


def resolve_rgb(data_root, filename):
    path = data_root / "rgbtvg/rgbtvg-images/all/rgb" / filename
    if path.is_file():
        return path
    if path.is_symlink():
        import os
        old = os.readlink(path)
        relocated_home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
        prefix = str(relocated_home.parent) + "/"
        if old.startswith(prefix):
            relocated = relocated_home / old[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/wevisone-vl-4b")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    torch.manual_seed(2026)
    integrity = verify(args.model, ROOT)
    plans, annotation_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                rgb_path = resolve_rgb(args.data_root, record[0])
                thermal_path = resolve_thermal(args.data_root, record[0])
                if not rgb_path.is_file() or not thermal_path.is_file():
                    raise FileNotFoundError((rgb_path, thermal_path))
                with Image.open(rgb_path) as rgb, Image.open(thermal_path) as thermal:
                    if rgb.size != thermal.size:
                        raise ValueError(f"RGB/T dimensions differ for {record[0]}: {rgb.size} vs {thermal.size}")
                if not str(record[3]).strip():
                    raise ValueError(f"Empty referring expression in {annotation}")
            annotation_hashes[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, full_n))
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records", flush=True)
    if args.check_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output exists: {args.output}; use --resume")
    lock = (args.output / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from wevisone_rgbt_runtime_zenith import PROMPT
    runtime_path = ROOT / "scripts/wevisone_rgbt_runtime_zenith.py"
    settings = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, integrity=integrity,
        author_inference_source="vendor/WeVisOneVL_zenith/wevisone_vl/engine.py",
        author_source_sha256=sha256(ROOT / "vendor/WeVisOneVL_zenith/wevisone_vl/engine.py"),
        category="specialist visual grounding/perception MLLM; 2026 WeVisOne-VL-4B",
        modality="paired original RGB and thermal channel repeated to RGB; no GT input",
        fusion="same frozen native Qwen3-VL visual encoder and projector; elementwise RGB+T sum of final image embeddings and every deepstack feature before original language decoder; no added parameters",
        thermal_conversion="stored uint8 first channel repeated three times; original dimensions; lossless atomic PNG",
        preprocessing="official Transformers AutoProcessor independently applied to RGB and repeated-three-channel thermal; native min_pixels=16*32*32, max_pixels=2025*32*32; no external resize/padding; RGB/T token ids and image grids must match",
        prompt=PROMPT,
        decoding=dict(backend="official Transformers", dtype="BF16", attention="sdpa", do_sample=False,
                      max_new_tokens=4096, repetition_penalty=1.05, use_cache=True, decode_matting=False),
        selection="first box in official parser output order; native 0..1000 xyxy to original pixels; no GT selection",
        environment_boundary="official Transformers 5.12.1 API; same WeVisOne model/processor and decoding as single-modality entry",
        versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "accelerate", "safetensors", "Pillow")},
        annotations=annotation_hashes, evaluator_sha256=sha256(Path(__file__).resolve()),
        runtime_sha256=sha256(runtime_path), limit=args.limit, seed=2026,
        metric="continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7")
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != settings:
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
            if row.get("index") != i or row.get("filename") != record[0] or row.get("caption") != str(record[3]) or row.get("gt_xyxy") != gt:
                raise ValueError(f"Resume identity mismatch at {pred_path}:{i}")
            pred = row.get("pred_xyxy")
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from wevisone_rgbt_runtime_zenith import Runtime
            runtime = Runtime(args.model, args.device, ROOT)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            print("Strict WeVisOne-VL checkpoint loading passed; RGB/T fusion hook installed", flush=True)
        print(f"{dataset}/{split}: resuming {n}/{len(records)}", flush=True)
        started = time.perf_counter()
        with pred_path.open("a", encoding="utf-8") as stream:
            for i in range(n, len(records)):
                record = records[i]
                rgb_path = resolve_rgb(args.data_root, record[0])
                thermal_source = resolve_thermal(args.data_root, record[0])
                thermal_path, thermal_digest = thermal_png(thermal_source)
                with Image.open(rgb_path) as image:
                    width, height = image.size
                result = runtime(rgb_path, thermal_path, str(record[3]))
                gt = gt_box(record)
                iou = box_iou_float32(result["pred_xyxy"], gt) if result["pred_xyxy"] else 0.0
                append_row(stream, dict(index=i, filename=record[0], caption=str(record[3]),
                    width=width, height=height, gt_xyxy=gt, iou=iou,
                    thermal_pixel_sha256=thermal_digest, **result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(result["pred_xyxy"] is None)
                multiple += int(len(result["candidate_boxes"]) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f"{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            correct50=c50, correct70=c70, invalid=invalid, resumed_records=len(cached),
            multiple_box_responses=multiple, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
