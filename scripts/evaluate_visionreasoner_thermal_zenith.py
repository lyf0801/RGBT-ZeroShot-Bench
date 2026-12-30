#!/usr/bin/env python3
"""Resumable thermal-only zero-shot evaluation for official VisionReasoner-7B."""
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
from visionreasoner_thermal_pixels_zenith import resolve_image, thermal_png

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
MODEL_REVISION = "d27f35b206b877ffacb6d0ae63c920bbd0d4a7c3"
MODEL_REPO = "Ricky06662/VisionReasoner-7B"
SOURCE_REVISION = "c013132276d85a3a3a4f03a6cd78d3e901e0128d"
OFFICIAL_WEIGHTS = {
    "model-00001-of-00004.safetensors": "e94f632b091abdf006be0cf7e7870fe9b83ad1f48f2d21aae6993327cf00711f",
    "model-00002-of-00004.safetensors": "e7c019b8f901f0b571543a6f4f839e0c6c06141729571650dc8e099e97c25786",
    "model-00003-of-00004.safetensors": "3530352d03f4e325f9ef734fab9fe5287e8d859f199f717bb3d71a829e1028a1",
    "model-00004-of-00004.safetensors": "4e48f4ccb35a919dd26905f73042af5d961d2d636a6a49ab7d0c792ac873ff20",
}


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
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/visionreasoner-7b")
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
    integrity_path = args.model / "integrity_verified.json"
    integrity = json.loads(integrity_path.read_text())
    if integrity.get("repo") != MODEL_REPO or integrity.get("revision") != MODEL_REVISION:
        raise ValueError("VisionReasoner checkpoint repo/revision differs from the pinned official model")
    if any(integrity.get("sha256", {}).get(name) != digest for name, digest in OFFICIAL_WEIGHTS.items()):
        raise ValueError("Official four-shard SHA256 manifest is incomplete or mismatched")
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(OFFICIAL_WEIGHTS):
        raise ValueError("Checkpoint index has unexpected shard names")
    for name, digest in integrity.get("sha256", {}).items():
        path = args.model / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Checkpoint integrity failure: {name}")

    plans, annotation_hashes = [], {}
    image_root = args.data_root / "rgbtvg/rgbtvg-images/all/ir"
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
    source_revision = (ROOT / "configs/references/visionreasoner/source_commit.txt").read_text().strip()
    if source_revision != SOURCE_REVISION:
        raise ValueError("Official source revision mismatch")
    runtime_path = ROOT / "scripts/visionreasoner_runtime_zenith.py"
    official_path = ROOT / "vendor/VisionReasoner_zenith/vision_reasoner/models/vision_reasoner_model.py"
    settings = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, integrity=integrity,
        source_revision=source_revision, official_implementation_sha256=sha256(official_path), category="general unified visual perception MLLM with native grounding detection",
        modality="thermal", thermal_conversion="original uint8 first channel repeat3; lossless PNG; no external resize", data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()), preprocessing="original-size thermal repeat3 -> official VisionReasoner resize to 840x840 bilinear",
        image_processor="checkpoint Qwen2VLImageProcessor; use_fast=False to preserve original processor",
        prompt="official DETECTION_TEMPLATE; expression lower().strip('.\\\"?!')",
        decoding=dict(dtype="bfloat16", attention="flash_attention_2", do_sample=False, max_new_tokens=2048),
        selection="first emitted native bbox_2d; no score or GT selection", annotations=annotation_hashes,
        evaluator_sha256=sha256(Path(__file__).resolve()), runtime_sha256=sha256(runtime_path),
        limit=args.limit, num_shards=args.num_shards, shard_id=args.shard_id,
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
            pred = row.get("pred_xyxy")
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from visionreasoner_runtime_zenith import Runtime
            runtime = Runtime(args.model, args.device, ROOT)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            print("Strict VisionReasoner checkpoint loading passed", flush=True)
        print(f"{dataset}/{split}: resuming {n}/{len(records)}", flush=True)
        started = time.perf_counter()
        with pred_path.open("a", encoding="utf-8") as stream:
            for i in range(n, len(records)):
                record = records[i]
                path = resolve_image(args.data_root, record[0])
                with Image.open(path) as image:
                    width, height = image.size
                thermal_image, thermal_hash = thermal_png(path)
                result = runtime(thermal_image, str(record[3]))
                result["thermal_rgb_sha256"] = thermal_hash
                gt = gt_box(record)
                iou = box_iou_float32(result["pred_xyxy"], gt) if result["pred_xyxy"] else 0.0
                append_row(stream, dict(index=i * args.num_shards + args.shard_id, filename=record[0],
                    caption=str(record[3]), width=width, height=height, gt_xyxy=gt, iou=iou, **result))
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
