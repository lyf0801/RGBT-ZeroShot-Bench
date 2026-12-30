#!/usr/bin/env python3
"""Sample-parallel RGB-T zero-shot evaluation for the official VLM-R1 REC-3B checkpoint."""
import argparse
from datetime import timedelta
import fcntl
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT)
import sys
sys.path.insert(0, sys_path)
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from vlmr1_rgbt_runtime_ddp import author_prompt
from rgbt_empty_protocol import ensure_compatible
from evaluate_vlmr1 import decode_boxes

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
REVISION = "b9a4c5aa915faddc7e129c3f61d630ceef73a911"
REPO = "omlab/Qwen2.5VL-3B-VLM-R1-REC-500steps"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(path, home):
    path = Path(path)
    if path.is_file():
        return path
    if path.is_symlink():
        target = Path(os.readlink(path))
        prefix = Path("../..")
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


def thermal_rgb(path):
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError(f"Expected stored uint8 thermal channel: {path}")
    return np.ascontiguousarray(np.repeat(array[..., None], 3, axis=2))


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/vlmr1-rec-3b")
    home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
    data = home / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    parser.add_argument("--data-root", type=Path, default=data / "image_data")
    parser.add_argument("--split-root", type=Path, default=data / "ref_data_shuffled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != args.num_shards or not 0 <= rank < world:
        parser.error('num-shards must match WORLD_SIZE and rank must be valid')
    distributed = world > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        args.device = f'cuda:{local_rank}'
        torch.distributed.init_process_group('nccl', device_id=torch.device(args.device),
                                             timeout=timedelta(hours=24))

    for name in ("config.json", "generation_config.json", "preprocessor_config.json",
                 "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json",
                 "integrity_verified.json"):
        if not (args.model / name).is_file():
            raise FileNotFoundError(args.model / name)
    integrity = json.loads((args.model / "integrity_verified.json").read_text())
    if integrity.get("repo") != REPO or integrity.get("revision") != REVISION:
        raise ValueError("Checkpoint is not the pinned official VLM-R1 REC revision")
    shard_names = set(json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"].values())
    if not shard_names.issubset(integrity.get("sha256", {})):
        raise ValueError("Missing official VLM-R1 shard SHA256")
    if rank == 0:
        for name in sorted(shard_names):
            if sha256(args.model / name) != integrity["sha256"][name]:
                raise ValueError(f"VLM-R1 checkpoint SHA256 mismatch: {name}")
        print('Official VLM-R1 checkpoint SHA256 checks passed', flush=True)
    if distributed:
        torch.distributed.barrier()

    image_root = args.data_root / "rgbtvg/rgbtvg-images/all"
    plans, annotations, pairs = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records_all = torch.load(annotation, map_location="cpu", weights_only=False)
            records = records_all if args.limit is None else records_all[:args.limit]
            for record in records:
                if not str(record[3]).strip():
                    raise ValueError(f"Empty expression in {annotation}")
                name = str(record[0])
                if name not in pairs:
                    pairs[name] = (
                        resolve_path(image_root / "rgb" / name, home),
                        resolve_path(image_root / "ir" / name, home))
            annotations[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, len(records_all)))
    for name, (rgb_path, thermal_path) in pairs.items():
        with Image.open(rgb_path) as image:
            rgb_size = image.size
        with Image.open(thermal_path) as image:
            thermal_size = image.size
        if rgb_size != thermal_size:
            raise ValueError(f"RGB/T geometry mismatch for {name}: {rgb_size} vs {thermal_size}")
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions, {len(pairs)} paired images", flush=True)
    if args.check_only:
        if distributed:
            torch.distributed.destroy_process_group()
        return

    args.output.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0:
        lock = (args.output / ".evaluation.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if distributed:
        torch.distributed.barrier()
    work_output = args.output / '.shards' / f'rank_{rank:02d}' if distributed else args.output
    work_output.mkdir(parents=True, exist_ok=True)
    source_file = ROOT / "vendor/VLM-R1/src/eval/test_rec_r1.py"
    source_revision = "90052f478646e38bc67363862f699b7afca6b337"
    settings = dict(model=REPO, revision=REVISION, source_revision=source_revision,
        checkpoint_integrity=integrity, modality="RGB+T",
        fusion="same frozen native Qwen2.5-VL vision tower and patch merger independently encode RGB/T; corresponding projected visual tokens raw-added before one native image-placeholder scatter",
        fusion_operator="A+B", thermal="stored uint8 first channel repeated3; no enhancement/windowing/pseudocolor",
        preprocessing="each original-size image independently uses the pinned Qwen2VLImageProcessor use_fast=False dynamic-resolution path; paired grids must match",
        prompt_source="exact existing RGB/T PROMPT from evaluate_vlmr1.py; expression verbatim followed by an unconditional literal period",
        prompt_policy="Please provide the bounding box coordinate of the region this sentence describes: {expression}. First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. Output the final answer in JSON format.",
        generation=dict(precision="bfloat16", attention="sdpa", do_sample=False, use_cache=True, max_new_tokens=256),
        coordinate_system="model-input pixel coordinates inverse-scaled by native image_grid_thw*patch_size; no clipping",
        parsing="author answer-tag and integer-list regex; first match only; one returned box per expression",
        selection="first official parsed answer box; no GT selection or union",
        annotations=annotations, data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
        datasets=args.datasets, splits=args.splits, limit=args.limit, single_process=not distributed,
        execution_shards=world, assignment="split_local_original_sample_index_mod_world_size",
        runtime_versions={key: importlib.metadata.version(key) for key in
            ("torch", "transformers", "qwen-vl-utils", "accelerate", "Pillow", "numpy")},
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in
            (Path(__file__).resolve(), ROOT / "scripts/vlmr1_rgbt_runtime_ddp.py",
             ROOT / "scripts/evaluate_vlmr1.py", ROOT / "scripts/evaluate_vlmr1_thermal.py",
             ROOT / "scripts/rgbt_empty_protocol.py", ROOT / "scripts/vlmr1_rgbt_bootstrap_zenith.py", source_file)},
        evaluator_sha256=sha256(Path(__file__).resolve()),
        metric="continuous float32 IoU; >=0.5 and >=0.7; invalid predictions count as misses")
    protocol = args.output / "protocol.json"
    if rank == 0:
        ensure_compatible(protocol, settings, resume=args.resume, reset_empty=False)
        atomic_json(protocol, settings)
    if distributed:
        torch.distributed.barrier()
        shard_settings = {**settings, 'rank': rank}
        ensure_compatible(work_output / 'protocol.json', shard_settings,
                          resume=args.resume, reset_empty=False)
        atomic_json(work_output / 'protocol.json', shard_settings)

    from vlmr1_rgbt_runtime_ddp import Runtime
    runtime = None
    metrics_path = work_output / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for dataset, split, all_records, full_n in plans:
        indices = list(range(rank, len(all_records), world))
        records = [all_records[i] for i in indices]
        prediction = work_output / dataset / f"{split}_predictions.jsonl"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(prediction, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f"Too many cached rows: {prediction}")
        c50 = sum(float(row.get("iou", 0)) >= .5 for row in rows)
        c70 = sum(float(row.get("iou", 0)) >= .7 for row in rows)
        invalid = sum(row.get("pred_xyxy") is None for row in rows)
        for offset, row in enumerate(rows):
            index = indices[offset]
            record = records[offset]
            if row.get("index") != index or row.get("filename") != record[0] or \
                    row.get("caption") != str(record[3]) or row.get("gt_xyxy") != gt_box(record):
                raise ValueError(f"Resume sample identity mismatch: {prediction}:{index}")
            if row.get('prompt') != author_prompt(str(record[3])):
                raise ValueError(f'Resume prompt mismatch: {prediction}:{index}')
            decoded, error = decode_boxes(row.get('response', ''), row['width'], row['height'],
                                           str(record[3]), row['input_width'], row['input_height'])
            iou = box_iou_float32(decoded, gt_box(record)) if decoded is not None else 0.0
            if (decoded != row.get('pred_xyxy') or error != row.get('parse_error')
                    or abs(iou - row.get('iou', -1)) > 1e-5):
                raise ValueError(f'Resume parse/geometry mismatch: {prediction}:{index}')
        if len(rows) < len(records) and runtime is None:
            runtime = Runtime(args.model, args.device)
            atomic_json(work_output / "loading_info.json", runtime.loading)
            print("Strict VLM-R1 checkpoint loading passed; RGB/T native visual A+B verified at the decoder input", flush=True)
        print(f"[GPU{local_rank}] {dataset}/{split}: resuming {len(rows)}/{len(records)}", flush=True)
        started = time.perf_counter()
        with prediction.open("a", encoding="utf-8") as stream:
            for offset in range(len(rows), len(records)):
                index = indices[offset]
                record = records[offset]
                rgb_path, thermal_path = pairs[str(record[0])]
                with Image.open(rgb_path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                    width, height = image.size
                thermal = thermal_rgb(thermal_path)
                result = runtime(rgb_path, thermal, str(record[3]))
                gt = gt_box(record)
                pred = result["pred_xyxy"]
                iou = float(box_iou_float32(pred, gt)) if pred is not None else 0.0
                row = dict(index=index, filename=record[0], caption=str(record[3]),
                    width=width, height=height, gt_xyxy=gt, iou=iou,
                    rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    thermal_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(), **result)
                append_row(stream, row)
                rows.append(row)
                c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None)
                if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(records):
                    print(f"[GPU{local_rank}] {dataset}/{split} {len(rows)}/{len(records)} global_index={index} Acc50={100*c50/len(rows):.2f} Acc70={100*c70/len(rows):.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
                if len(rows) == 1:
                    atomic_json(work_output / "first_fusion_audit.json", result["fusion_audit"])
        metrics.setdefault(dataset, {})[split] = dict(n=len(rows), full_split_n=full_n,
            complete=len(rows) == full_n, correct50=c50, correct70=c70, invalid=invalid,
            acc50=c50/max(len(rows), 1), acc70=c70/max(len(rows), 1),
            mean_iou=sum(float(row.get("iou", 0)) for row in rows)/max(len(rows), 1),
            prediction_file=str(prediction))
        atomic_json(metrics_path, metrics)
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        merged = {}
        for dataset, split, records, full_n in plans:
            rows = []
            for worker in range(world):
                shard = args.output / '.shards' / f'rank_{worker:02d}' if distributed else work_output
                saved = read_rows(shard / dataset / f'{split}_predictions.jsonl')
                if [row.get('index') for row in saved] != list(range(worker, len(records), world)):
                    raise ValueError(f'Missing/duplicate/reordered shard indices: {dataset}/{split}, rank={worker}')
                rows.extend(saved)
            rows.sort(key=lambda row: row['index'])
            if [row['index'] for row in rows] != list(range(len(records))):
                raise ValueError(f'Incomplete merged split: {dataset}/{split}')
            c50 = c70 = invalid = 0
            total_iou = 0.0
            for index, (record, row) in enumerate(zip(records, rows)):
                if (row.get('filename') != record[0] or row.get('caption') != str(record[3])
                        or row.get('gt_xyxy') != gt_box(record)
                        or row.get('prompt') != author_prompt(str(record[3]))):
                    raise ValueError(f'Merged annotation/prompt mismatch: {dataset}/{split}:{index}')
                pred, error = decode_boxes(row['response'], row['width'], row['height'],
                                          str(record[3]), row['input_width'], row['input_height'])
                iou = box_iou_float32(pred, gt_box(record)) if pred is not None else 0.0
                if pred != row['pred_xyxy'] or error != row['parse_error'] or abs(iou-row['iou']) > 1e-5:
                    raise ValueError(f'Merged box/IoU mismatch: {dataset}/{split}:{index}')
                c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None)
                total_iou += iou
            dest = args.output / dataset / f'{split}_predictions.jsonl'
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix('.jsonl.merge.tmp')
            with temporary.open('w', encoding='utf-8') as stream:
                for row in rows:
                    append_row(stream, row)
            temporary.replace(dest)
            merged.setdefault(dataset, {})[split] = dict(n=len(rows), full_split_n=full_n,
                complete=len(rows) == full_n, correct50=c50, correct70=c70, invalid=invalid,
                acc50=c50/max(len(rows),1), acc70=c70/max(len(rows),1),
                mean_iou=total_iou/max(len(rows),1), prediction_file=str(dest))
        atomic_json(args.output / 'metrics.json', merged)
        atomic_json(args.output / 'complete.json', dict(
            complete=all(v['complete'] for d in merged.values() for v in d.values()),
            records=sum(v['n'] for d in merged.values() for v in d.values()),
            actual_gpu_count=world, single_process=not distributed))
        print('VLM-R1 RGB-T selected splits merged and verified', flush=True)
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
