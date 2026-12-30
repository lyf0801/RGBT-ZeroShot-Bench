#!/usr/bin/env python3
"""Single-GPU RGB-T zero-shot evaluation for VisionReasoner-7B."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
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
MODEL_REPO = "Ricky06662/VisionReasoner-7B"
MODEL_REVISION = "d27f35b206b877ffacb6d0ae63c920bbd0d4a7c3"
SOURCE_REVISION = "c013132276d85a3a3a4f03a6cd78d3e901e0128d"
WEIGHTS = {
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


def thermal_rgb(path):
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError(f"Expected stored uint8 thermal channel: {path}")
    return np.ascontiguousarray(np.repeat(array[..., None], 3, axis=2))


def resolve_path(path, home):
    path = Path(path)
    if path.is_file():
        return path
    if path.is_symlink():
        target = Path(os.readlink(path))
        prefix = Path("../..")
        if target.is_absolute():
            try:
                relative = target.relative_to(prefix)
            except ValueError:
                relative = None
            if relative is not None:
                candidates = [home / relative]
                for candidate in candidates:
                    if candidate.is_file():
                        return candidate
    raise FileNotFoundError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/visionreasoner-7b")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    torch.manual_seed(2026)

    integrity = json.loads((args.model / "integrity_verified.json").read_text())
    if integrity.get("repo") != MODEL_REPO or integrity.get("revision") != MODEL_REVISION:
        raise ValueError("VisionReasoner checkpoint repo/revision mismatch")
    if any(integrity.get("sha256", {}).get(name) != digest for name, digest in WEIGHTS.items()):
        raise ValueError("Official VisionReasoner weight manifest mismatch")
    for name, digest in integrity["sha256"].items():
        path = args.model / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Checkpoint integrity failure: {name}")

    image_roots = args.data_root / "rgbtvg/rgbtvg-images/all"
    plans, annotation_hashes = [], {}
    pairs = {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            all_records = torch.load(annotation, map_location="cpu", weights_only=False)
            records = all_records if args.limit is None else all_records[:args.limit]
            for index, record in enumerate(records):
                if not str(record[3]).strip():
                    raise ValueError(f"Empty expression in {annotation}:{index}")
                name = str(record[0])
                if name not in pairs:
                    home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
                    rgb = resolve_path(image_roots / "rgb" / name, home)
                    thermal = resolve_path(image_roots / "ir" / name, home)
                    pairs[name] = (rgb, thermal)
            annotation_hashes[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, len(all_records)))
    for name, (rgb, thermal) in pairs.items():
        with Image.open(rgb) as image:
            rgb_size = image.size
        with Image.open(thermal) as image:
            thermal_size = image.size
        if rgb_size != thermal_size:
            raise ValueError(f"RGB/T registration geometry mismatch for {name}: {rgb_size} vs {thermal_size}")
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions, {len(pairs)} paired images", flush=True)
    if args.check_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_revision = (ROOT / "configs/references/visionreasoner/source_commit.txt").read_text().strip()
    if source_revision != SOURCE_REVISION:
        raise ValueError("Official VisionReasoner source revision mismatch")
    files = [Path(__file__).resolve(), ROOT / "scripts/visionreasoner_rgbt_runtime_zenith.py",
             ROOT / "scripts/visionreasoner_runtime_zenith.py",
             ROOT / "vendor/VisionReasoner_zenith/vision_reasoner/models/vision_reasoner_model.py"]
    settings = dict(model=MODEL_REPO, revision=MODEL_REVISION, source_revision=source_revision,
        checkpoint_sha256=integrity["sha256"], source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in files},
        modality="RGB+T", fusion="same frozen VisionReasoner Qwen2.5-VL vision tower and merger independently encode RGB/T; corresponding native projected image tokens raw-added before single image-placeholder scatter",
        fusion_operator="A+B", thermal="stored uint8 first channel repeated exactly three times; no enhancement or resize before official processor",
        preprocessing="each original-size modality independently passes the exact author pipeline: bilinear resize to 840x840 then checkpoint processor; native grids and token IDs must match",
        prompt="official DETECTION_TEMPLATE; expression lower().strip('.\\\"?!')",
        generation=dict(dtype="bfloat16", attention="flash_attention_2", do_sample=False, use_cache=True, max_new_tokens=2048),
        output_selection="first native bbox; no GT selection or box union", annotations=annotation_hashes,
        limit=args.limit, datasets=args.datasets, splits=args.splits, single_process=True, num_shards=1,
        metric="continuous float32 IoU; thresholds >=0.5 and >=0.7; invalid boxes count as misses")
    protocol = args.output / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != settings:
            raise ValueError("Protocol mismatch; resume only with identical inputs")
    else:
        if list(args.output.rglob("*_predictions.jsonl")):
            raise ValueError("Predictions exist without protocol; preserve and audit before restarting")
        atomic_json(protocol, settings)

    from visionreasoner_rgbt_runtime_zenith import Runtime
    runtime = None
    metrics = json.loads((args.output / "metrics.json").read_text()) if (args.output / "metrics.json").exists() else {}
    for dataset, split, records, full_n in plans:
        prediction = args.output / dataset / f"{split}_predictions.jsonl"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(prediction, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f"Too many cached rows: {prediction}")
        c50 = sum(float(row.get("iou", 0)) >= .5 for row in rows)
        c70 = sum(float(row.get("iou", 0)) >= .7 for row in rows)
        invalid = sum(row.get("pred_xyxy") is None for row in rows)
        for i, row in enumerate(rows):
            rec = records[i]
            if row.get("index") != i or row.get("filename") != rec[0] or row.get("caption") != str(rec[3]) or row.get("gt_xyxy") != gt_box(rec):
                raise ValueError(f"Resume identity mismatch at {prediction}:{i}")
        if len(rows) < len(records) and runtime is None:
            runtime = Runtime(args.model, args.device, ROOT)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            print("Strict VisionReasoner checkpoint load passed; frozen RGB/T features are summed before native language decoding", flush=True)
        print(f"{dataset}/{split}: resuming {len(rows)}/{len(records)}", flush=True)
        started = time.perf_counter()
        with prediction.open("a", encoding="utf-8") as stream:
            for index in range(len(rows), len(records)):
                record = records[index]
                rgb_path, thermal_path = pairs[str(record[0])]
                with Image.open(rgb_path) as im:
                    width, height = im.size
                    rgb_hash = hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()
                thermal = thermal_rgb(thermal_path)
                t_hash = hashlib.sha256(thermal.tobytes()).hexdigest()
                result = runtime(rgb_path, thermal, str(record[3]))
                gt = gt_box(record)
                pred = result["pred_xyxy"]
                iou = float(box_iou_float32(pred, gt)) if pred is not None else 0.0
                row = dict(index=index, filename=record[0], caption=str(record[3]), width=width, height=height,
                           gt_xyxy=gt, iou=iou, rgb_sha256=rgb_hash, thermal_sha256=t_hash, **result)
                append_row(stream, row)
                rows.append(row)
                c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None)
                if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(records):
                    print(f"{dataset}/{split} {len(rows)}/{len(records)} Acc50={100*c50/len(rows):.2f} Acc70={100*c70/len(rows):.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=len(rows), full_split_n=full_n, complete=len(rows) == full_n,
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(len(rows), 1), acc70=c70/max(len(rows), 1),
            mean_iou=sum(float(row.get("iou", 0)) for row in rows)/max(len(rows), 1), prediction_file=str(prediction))
        atomic_json(args.output / "metrics.json", metrics)
    atomic_json(args.output / "complete.json", dict(complete=all(v["complete"] for x in metrics.values() for v in x.values()),
        records=sum(v["n"] for x in metrics.values() for v in x.values()), actual_gpu_count=1, single_process=True))
    print("VisionReasoner RGB-T selected splits complete", flush=True)


if __name__ == "__main__":
    main()
