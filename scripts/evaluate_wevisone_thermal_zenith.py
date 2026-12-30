#!/usr/bin/env python3
"""Resumable thermal-only zero-shot evaluation for official WeVisOne-VL-4B."""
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
from wevisone_integrity_zenith import REPO as MODEL_REPO, REVISION as MODEL_REVISION, verify


from wevisone_thermal_pixels import resolve_image, thermal_png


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
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/wevisone-vl-4b")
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
    runtime_path = ROOT / "scripts/wevisone_runtime_zenith.py"
    from wevisone_runtime_zenith import PROMPT, parse_boxes
    settings = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, integrity=integrity,
        author_inference_source="vendor/WeVisOneVL_zenith/wevisone_vl/engine.py",
        author_source_sha256=sha256(ROOT / "vendor/WeVisOneVL_zenith/wevisone_vl/engine.py"),
        category="specialist visual grounding/perception MLLM; 2026 WeVisOne-VL-4B",
        modality="original thermal first channel repeated three times plus referring expression; no RGB or GT input",
        thermal_conversion="stored uint8 first channel repeat3; original dimensions; lossless atomic PNG",
        thermal_pixels_sha256=sha256(ROOT/"scripts/wevisone_thermal_pixels.py"),
        data_root=str(args.data_root.resolve()),split_root=str(args.split_root.resolve()),
        preprocessing="official Transformers engine AutoProcessor; native min_pixels=16*32*32, max_pixels=2025*32*32; no external resize/padding",
        prompt=PROMPT,
        decoding=dict(backend="official Transformers", dtype="BF16", attention="sdpa", do_sample=False,
                      max_new_tokens=4096, repetition_penalty=1.05, use_cache=True,
                      decode_matting=False),
        selection="first box in official parser output order; native 0..1000 xyxy to original pixels; no GT selection",
        parser_boundary="official evaluation parser and single-target RefCOCOg prompt; first-box policy is the single-target benchmark adapter; no mask conversion",
        environment_boundary="official Transformers 5.12.1 inference API; existing Torch 2.9.1/CUDA12.8 runtime rather than author's Torch2.11; official Transformers backend, not the paper's vLLM benchmark backend",
        versions={name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "accelerate", "safetensors", "Pillow")},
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
            parsed = parse_boxes(row["response"], row["width"], row["height"])
            if any(row.get(k) != v for k, v in parsed.items()) or not row.get("thermal_pixel_sha256"):
                raise ValueError(f"Saved thermal response parsing mismatch: {pred_path}:{i}")
            pred = row.get("pred_xyxy")
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from wevisone_runtime_zenith import Runtime
            runtime = Runtime(args.model, args.device, ROOT)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            print("Strict WeVisOne-VL checkpoint loading passed", flush=True)
        print(f"{dataset}/{split}: resuming {n}/{len(records)}", flush=True)
        started = time.perf_counter()
        with pred_path.open("a", encoding="utf-8") as stream:
            for i in range(n, len(records)):
                record = records[i]
                path, pixel_sha256 = thermal_png(resolve_image(args.data_root, record[0]))
                with Image.open(path) as image:
                    width, height = image.size
                result = runtime(path, str(record[3]))
                gt = gt_box(record)
                iou = box_iou_float32(result["pred_xyxy"], gt) if result["pred_xyxy"] else 0.0
                append_row(stream, dict(index=i * args.num_shards + args.shard_id, filename=record[0],
                    caption=str(record[3]), width=width, height=height, gt_xyxy=gt, iou=iou,
                    thermal_pixel_sha256=pixel_sha256, **result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(result["pred_xyxy"] is None); multiple += int(len(result["candidate_boxes"]) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f"{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            shard_complete=n == len(records), correct50=c50, correct70=c70, invalid=invalid,
            resumed_records=len(cached), multiple_box_responses=multiple, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
