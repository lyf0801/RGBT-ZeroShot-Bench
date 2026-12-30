#!/usr/bin/env python3
"""Vision-R1 RGB+thermal zero-shot REC with frozen native visual-feature addition."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from datasets.rgbt_grounding import split_path
from verify_mllm_zero_shot import box_iou_float32
from visionr1_protocol import build_prompt, parse_response
from visionr1_rgbt_runtime import CHECKPOINT, Runtime

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def resolve_image(path, home):
    path = Path(path)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = "../../"
        if target.startswith(prefix):
            alternate = home / target[len(prefix):]
            if alternate.is_file():
                return alternate
    raise FileNotFoundError(path)


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


def check_existing(path, records):
    rows = []
    if path.exists():
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            index = len(rows)
            if index >= len(records):
                raise ValueError(f"Too many saved rows: {path}")
            record = records[index]
            if (row.get("index") != index or row.get("filename") != record[0]
                    or row.get("caption") != str(record[3])
                    or row.get("gt_xyxy") != gt_box(record)):
                raise ValueError(f"Saved annotation identity mismatch: {path}:{index}")
            parsed = parse_response(row["response"], row["width"], row["height"],
                                    row["input_width"], row["input_height"])
            if parsed != row.get("parsed"):
                raise ValueError(f"Saved coordinate decode mismatch: {path}:{index}")
            iou = box_iou_float32(parsed["pred_xyxy"], row["gt_xyxy"]) if parsed["pred_xyxy"] else 0.0
            if abs(iou - row["iou"]) > 1e-5:
                raise ValueError(f"Saved IoU mismatch: {path}:{index}")
            rows.append(row)
    return rows


def main():
    home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
    data = home / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=data / "image_data")
    parser.add_argument("--split-root", type=Path, default=data / "ref_data_shuffled")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.log_interval <= 0:
        parser.error("--log-interval must be positive")
    args.output = args.output.resolve()
    if args.limit is not None and args.output.name == "full":
        parser.error("Limited smoke runs cannot write to the full output directory")

    plans = []
    annotations = {}
    paired = {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            total = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                if not str(record[3]).strip():
                    raise ValueError(f"Empty expression in {annotation}")
                name = str(record[0])
                if name not in paired:
                    rgb = resolve_image(args.data_root / "rgbtvg/rgbtvg-images/all/rgb" / name, home)
                    thermal = resolve_image(args.data_root / "rgbtvg/rgbtvg-images/all/ir" / name, home)
                    with Image.open(rgb) as image:
                        rgb_size = image.size
                    with Image.open(thermal) as image:
                        thermal_size = image.size
                        thermal_mode = image.mode
                    if rgb_size != thermal_size:
                        raise ValueError(f"RGB/T dimensions differ for {name}: {rgb_size} vs {thermal_size}")
                    if thermal_mode not in ("L", "RGB", "RGBA"):
                        raise ValueError(f"Unsupported thermal image mode {thermal_mode}: {name}")
                    paired[name] = (rgb, thermal, rgb_size, thermal_mode)
            annotations[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, total, annotation))
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records, "
          f"{len(paired)} paired images", flush=True)
    if args.check_only:
        return

    integrity_path = CHECKPOINT / "integrity_verified.json"
    integrity = json.loads(integrity_path.read_text())
    index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())
    shard_names = set(index["weight_map"].values())
    if integrity.get("repo") != "JefferyZhan/Qwen2.5-VL-7B-Instruct-Vision-R1":
        raise ValueError("Unexpected Vision-R1 checkpoint provenance")
    if not shard_names.issubset(integrity.get("sha256", {})):
        raise ValueError("Vision-R1 checkpoint integrity manifest is incomplete")
    for name in sorted(shard_names):
        if sha256(CHECKPOINT / name) != integrity["sha256"][name]:
            raise ValueError(f"Vision-R1 checkpoint SHA256 mismatch: {name}")

    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    settings = dict(
        model="JefferyZhan/Qwen2.5-VL-7B-Instruct-Vision-R1",
        checkpoint_integrity=integrity,
        input_modality="RGB+T",
        fusion="frozen native Qwen2.5-VL vision tower+merger outputs; elementwise RGB+T sum before language image-token scatter",
        prompt=build_prompt("{expression}"),
        prompt_source="Vision-R1 official inference protocol; scripts/visionr1_protocol.py",
        preprocessing="official Vision-R1 AutoProcessor(use_fast=True,min_pixels=28*28,max_pixels=12800*28*28); RGB original size; uint8 thermal channel 0 repeated to RGB; dynamic processor runs independently per modality",
        generation={"use_cache": True, "max_new_tokens": 1024, "checkpoint_defaults": "unchanged"},
        decoding="official Vision-R1 parser and per-modality image_grid_thw*patch_size coordinate mapping; single prediction box; no GT selection",
        precision="checkpoint torch_dtype=auto; frozen; no quantization",
        annotations=annotations, datasets=args.datasets, splits=args.splits, limit=args.limit,
        evaluator_sha256=sha256(Path(__file__).resolve()),
        runtime_sha256=sha256(ROOT / "scripts/visionr1_rgbt_runtime.py"),
        runtime_versions={n: importlib.metadata.version(n) for n in ("torch", "transformers", "qwen-vl-utils", "Pillow", "numpy")},
        metric="float32 continuous xyxy IoU >= 0.5/0.7; invalid boxes are misses",
        single_process=True, requested_device=args.device,
    )
    if protocol_path.exists():
        prior = json.loads(protocol_path.read_text())
        if prior != settings:
            raise ValueError("RGB-T protocol mismatch; use a new output directory for changed settings")
    elif list(args.output.rglob("*_predictions.jsonl")):
        raise ValueError("Prediction files exist without their protocol")
    else:
        atomic_json(protocol_path, settings)

    metrics_path = args.output / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    predictor = None
    for dataset, split, records, full_n, annotation in plans:
        prediction = args.output / dataset / f"{split}_predictions.jsonl"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        rows = check_existing(prediction, records)
        if len(rows) == len(records):
            print(f"{dataset}/{split}: already complete {len(rows)}/{len(records)}", flush=True)
            continue
        if predictor is None:
            predictor = Runtime(args.device)
            atomic_json(args.output / "model_runtime.json", {
                "python": sys.executable,
                "torch": torch.__version__,
                "device": args.device,
                "parameter_count": sum(p.numel() for p in predictor.model.parameters()),
                "weight_dtype": str(next(predictor.model.parameters()).dtype),
                "attention": predictor.model.config._attn_implementation,
                "loading_info": predictor.loading,
                "frozen": not any(p.requires_grad for p in predictor.model.parameters()),
                "single_process": True,
            })
            print("Vision-R1 RGB-T loaded: frozen native visual A+B before original language scatter; single GPU", flush=True)
        c50 = sum(float(row["iou"]) >= 0.5 for row in rows)
        c70 = sum(float(row["iou"]) >= 0.7 for row in rows)
        invalid = sum(row["parsed"]["pred_xyxy"] is None for row in rows)
        iou_sum = sum(float(row["iou"]) for row in rows)
        started = time.perf_counter()
        print(f"{dataset}/{split}: resuming {len(rows)}/{len(records)}", flush=True)
        with prediction.open("a", encoding="utf-8") as stream:
            for i in range(len(rows), len(records)):
                record = records[i]
                name = str(record[0])
                rgb_path, thermal_path, (width, height), thermal_mode = paired[name]
                with Image.open(rgb_path) as source:
                    rgb_image = source.convert("RGB")
                with Image.open(thermal_path) as source:
                    thermal_image = source.copy()
                expression = str(record[3])
                prompt = build_prompt(expression)
                result = predictor(rgb_image, thermal_image, prompt)
                parsed = parse_response(result["response"], width, height,
                                        result["input_width"], result["input_height"])
                gt = gt_box(record)
                pred = parsed["pred_xyxy"]
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                row = dict(index=i, filename=name, caption=expression,
                           input_phrase=expression, task_prompt=prompt,
                           actual_chat_prompt=result["actual_chat_prompt"],
                           input_modality="RGB+T", width=width, height=height,
                           input_width=result["input_width"], input_height=result["input_height"],
                           thermal_mode=thermal_mode, response=result["response"],
                           parsed=parsed, gt_xyxy=gt, iou=iou,
                           fusion="A+B", fusion_audit=result["fusion_audit"],
                           pixel_values_shape=result["pixel_values_shape"],
                           input_ids_shape=result["input_ids_shape"])
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                c50 += int(iou >= 0.5)
                c70 += int(iou >= 0.7)
                invalid += int(pred is None)
                iou_sum += iou
                if len(rows) == 1 or len(rows) % args.log_interval == 0 or len(rows) == len(records):
                    os.fsync(stream.fileno())
                    print(f"{dataset}/{split} {len(rows)}/{len(records)} "
                          f"Acc50={100*c50/len(rows):.2f} Acc70={100*c70/len(rows):.2f} "
                          f"invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(
            n=len(rows), full_split_n=full_n, complete=len(rows) == full_n,
            correct50=c50, correct70=c70, invalid=invalid,
            acc50=c50 / max(len(rows), 1), acc70=c70 / max(len(rows), 1),
            mean_iou=iou_sum / max(len(rows), 1), annotation_sha256=sha256(annotation),
            prediction_file=str(prediction))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
