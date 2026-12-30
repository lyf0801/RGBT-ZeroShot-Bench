#!/usr/bin/env python3
"""Eight-rank RealVLG RGB-T inference with frozen visual-feature addition."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from datasets.rgbt_grounding import split_path
from realvlgr1_rgbt_runtime import CHECKPOINT, PROMPT, REVISION, Runtime, parse_official_box
from realvlgr1_thermal_pixels import resolve_image, thermal_image
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1] / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def read_thermal(path):
    with Image.open(path) as source:
        mode = source.mode
    image, _ = thermal_image(path)
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected stored uint8 thermal pixels, got {array.dtype}/{array.shape}: {path}")
    if not (np.array_equal(array[..., 0], array[..., 1])
            and np.array_equal(array[..., 0], array[..., 2])):
        raise ValueError(f"Thermal channels are not identical: {path}")
    return np.ascontiguousarray(array), mode


def resolve_rgb(data_root, filename, home):
    path = data_root / "rgbtvg/rgbtvg-images/all/rgb" / filename
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = "../../"
        if target.startswith(prefix):
            relocated = home / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def make_plans(args, verify_headers=True):
    plans = []
    annotations = {}
    image_pairs = {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full_size = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                phrase = str(record[3])
                if not phrase.strip():
                    raise ValueError(f"Empty official REC expression: {annotation}:{index}")
                filename = str(record[0])
                if filename not in image_pairs:
                    rgb = resolve_rgb(args.data_root, filename, args.home)
                    thermal = resolve_image(args.data_root, filename)
                    if verify_headers:
                        with Image.open(rgb) as image:
                            rgb_size = image.size
                        with Image.open(thermal) as image:
                            thermal_size = image.size
                            thermal_mode = image.mode
                        if rgb_size != thermal_size:
                            raise ValueError(f"RGB/T geometry differs for {filename}: {rgb_size}/{thermal_size}")
                        if thermal_mode not in ("L", "RGB", "RGBA"):
                            raise ValueError(f"Unsupported stored thermal mode {thermal_mode}: {thermal}")
                    image_pairs[filename] = (str(rgb), str(thermal))
                expected.append(dict(dataset=dataset, split=split, index=index, filename=filename,
                                     caption=phrase, gt_xyxy=gt_box(record), input_modality="RGB+T",
                                     task_prompt=PROMPT.format(expression=phrase.strip())))
            plans.append((dataset, split, expected, full_size))
            annotations[f"{dataset}/{split}"] = sha256(annotation)
    return plans, annotations, image_pairs


def protocol(args, annotations):
    integrity_path = CHECKPOINT / "integrity_verified.json"
    integrity = json.loads(integrity_path.read_text())
    if integrity.get("repo") != "cslinfeili/RealVLG-R1_GSPO_Bbox_3B" or integrity.get("revision") != REVISION:
        raise ValueError("Pinned official RealVLG checkpoint integrity record differs")
    model_index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())
    shards = sorted(set(model_index["weight_map"].values()))
    for shard in shards:
        if shard not in integrity.get("sha256", {}) or not (CHECKPOINT / shard).is_file():
            raise ValueError(f"Missing verified official checkpoint shard: {shard}")
    for name, expected_sha in integrity["sha256"].items():
        if sha256(CHECKPOINT / name) != expected_sha:
            raise ValueError("Official checkpoint asset SHA256 differs: " + name)
    return dict(
        model="cslinfeili/RealVLG-R1_GSPO_Bbox_3B", revision=REVISION,
        checkpoint_integrity_sha256=sha256(integrity_path),
        checkpoint_shards={name: integrity["sha256"][name] for name in shards},
        source_commit="3dfab4821cab13f64f41988c1849f7aaab5b1484",
        official_prompt=PROMPT,
        source="vendor/RealVLG-R1/evaluation/qwen_infer.py + eval_bbox.py",
        preprocessing="official Qwen2.5-VL AutoProcessor and qwen_vl_utils dynamic-resolution still-image path; each original-size RGB and repeated-channel thermal image is encoded independently",
        input_modality="RGB+T", fusion="frozen native Qwen2.5-VL visual+merger output RGB + T before original language image-token scatter",
        fusion_operator="elementwise raw addition; no new trainable layer, projection, normalization or dimension change",
        generation=dict(do_sample=False, use_cache=True, max_new_tokens=512),
        precision="BF16; official FlashAttention2; one frozen model replica per GPU",
        coordinate_system="original-image pixel xyxy, matching official evaluation/eval_bbox.py; no scaling or clipping",
        selection="official <answer> parser, one coordinate tuple; no GT-based selection",
        metrics="float32 continuous xyxy IoU >= 0.5 / 0.7",
        sharding="index % world_size per split",
        datasets=args.datasets, splits=args.splits, limit=args.limit,
        annotations=annotations, data_root=str(args.data_root.resolve()),
        runtime_versions={name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "qwen-vl-utils", "accelerate", "flash-attn", "Pillow", "numpy")},
        evaluator_sha256=sha256(Path(__file__).resolve()),
        runtime_sha256=sha256(ROOT / "scripts/realvlgr1_rgbt_runtime.py"),
        thermal_helper_sha256=sha256(ROOT / "scripts/realvlgr1_thermal_pixels.py"),
        supporting_sources={name: sha256(ROOT / name) for name in (
            "scripts/realvlgr1_rgbt_bootstrap.py", "scripts/realvlgr1_rgbt_dependencies.py",
            "scripts/custom_tasks/realvlgr1_rgbt_zenith.sh", "scripts/rexseek_resume.py",
            "scripts/verify_mllm_zero_shot.py", "datasets/rgbt_grounding.py")},
    )


def verify_shard_rows(rows, expected, path, rank=None, world_size=None):
    rank = dist.get_rank() if rank is None else rank
    world_size = dist.get_world_size() if world_size is None else world_size
    assigned = [row for row in expected if row["index"] % world_size == rank]
    if len(rows) > len(assigned):
        raise ValueError(f"Too many cached shard rows: {path}")
    for position, row in enumerate(rows):
        meta = assigned[position]
        if any(row.get(key) != meta[key] for key in
               ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality", "task_prompt")):
            raise ValueError(f"Shard resume identity mismatch: {path}:{position}")
        if (row.get("task_prompt") != PROMPT.format(expression=meta["caption"].strip())
                or row.get("input_phrase") != meta["caption"].strip()
                or row.get("rank") != rank or row.get("fusion") != "A+B"):
            raise ValueError(f"Official task prompt mismatch: {path}:{position}")
        audit = row.get("fusion_audit", {})
        for key in ("raw_sum_exact", "actual_language_inputs_exact", "native_mrope_positions_exact",
                    "native_attention_mask_exact", "actual_first_decoder_inputs_exact"):
            if not audit.get(key):
                raise ValueError(f"Missing actual fused-input evidence {key}: {path}:{position}")
        if any(audit.get(key) != 1 for key in
               ("rgb_encoder_calls", "thermal_encoder_calls", "fusion_calls",
                "language_prefill_calls", "first_decoder_prefill_calls")):
            raise ValueError(f"Unexpected native fusion call count: {path}:{position}")
        pred = row.get("pred_xyxy")
        if pred is not None and (len(pred) != 4 or not all(math.isfinite(float(x)) for x in pred)
                                 or pred[2] <= pred[0] or pred[3] <= pred[1]):
            raise ValueError(f"Invalid parsed official box: {path}:{position}")
        parsed, error = parse_official_box(row["response"])
        if pred != parsed or row.get("parse_error") != error:
            raise ValueError(f"Saved answer does not match official tuple parser: {path}:{position}")
        score = float(box_iou_float32(pred, meta["gt_xyxy"])) if pred is not None else 0.0
        if not math.isfinite(row.get("iou", float("nan"))) or abs(row["iou"] - score) > 1e-6:
            raise ValueError(f"Saved IoU differs from FP32 recomputation: {path}:{position}")
        grid = row.get("image_grid_thw")
        if (not grid or audit.get("image_grid_thw") != grid
                or audit.get("feature_shape") != [int(np.prod(grid[0])) // 4, 2048]
                or audit.get("feature_dtype") != "torch.bfloat16"):
            raise ValueError(f"Unexpected native projected RealVLG grid/features: {path}:{position}")
        if row.get("output_tokens") != len(row.get("response_token_ids", [])):
            raise ValueError(f"Saved token count differs: {path}:{position}")


def summary(rows, full_size, selected_size):
    ious = [float(row["iou"]) for row in rows]
    count = len(rows)
    c50 = sum(value >= 0.5 for value in ious)
    c70 = sum(value >= 0.7 for value in ious)
    return dict(n=count, full_split_n=full_size, selected_n=selected_size,
                complete=count == full_size, selected_complete=count == selected_size,
                correct50=c50, correct70=c70, invalid=sum(row["pred_xyxy"] is None for row in rows),
                acc50=c50 / max(count, 1), acc70=c70 / max(count, 1),
                mean_iou=sum(ious) / max(count, 1))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".merge.tmp")
    with tmp.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def merge_shards(output, plans, world_size):
    metrics = {}
    for dataset, split, expected, full_size in plans:
        merged = []
        seen = set()
        for rank in range(world_size):
            path = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"
            rows = read_rows(path, repair_tail=False)
            verify_shard_rows(rows, expected, path, rank, world_size)
            assigned = [row for row in expected if row["index"] % world_size == rank]
            if len(rows) != len(assigned):
                raise ValueError(f"Rank {rank} incomplete for {dataset}/{split}: {len(rows)}/{len(assigned)}")
            for position, row in enumerate(rows):
                meta = assigned[position]
                if row.get("index") != meta["index"] or row.get("filename") != meta["filename"]:
                    raise ValueError(f"Rank {rank} row/order mismatch for {dataset}/{split}:{position}")
                if row["index"] in seen:
                    raise ValueError(f"Duplicate sample index during merge: {dataset}/{split}/{row['index']}")
                seen.add(row["index"])
                merged.append(row)
        if len(seen) != len(expected):
            raise ValueError(f"Missing sample indices in merge for {dataset}/{split}")
        merged.sort(key=lambda row: row["index"])
        write_jsonl(output / dataset / f"{split}_predictions.jsonl", merged)
        metrics.setdefault(dataset, {})[split] = summary(merged, full_size, len(expected)) | {
            "prediction_file": str(output / dataset / f"{split}_predictions.jsonl")}
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "complete.json", dict(
        selected_complete=True,
        complete=all(value["complete"] for splits in metrics.values() for value in splits.values()),
        records=sum(value["n"] for splits in metrics.values() for value in splits.values()),
        actual_gpu_count=world_size, distributed_inference=True,
        sharding="index % world_size per split", protocol_sha256=sha256(output / "protocol.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
    data = home / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    parser.add_argument("--data-root", type=Path, default=data / "image_data")
    parser.add_argument("--split-root", type=Path, default=data / "ref_data_shuffled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-world-size", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.home = home
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.limit is not None and args.output.name == "full":
        parser.error("Limited smoke runs cannot write the canonical full directory")
    if args.output.name == "full" and args.expected_world_size != 8:
        parser.error("Canonical full requires exactly eight ranks")
    if args.expected_world_size not in (2, 8):
        parser.error("Use eight ranks for production or two ranks for isolated diagnostics")
    if any(args.output.resolve().is_relative_to((ROOT / "runs" / name).resolve())
           for name in ("custom_official_rgb", "custom_official_t")):
        parser.error("RGB/T single-modal outputs are protected")
    if args.check_only:
        if int(os.environ.get("RANK", "0")) != 0:
            return
        plans, annotations, pairs = make_plans(args)
        result = dict(splits=len(plans), records=sum(len(p[2]) for p in plans), paired_images=len(pairs),
                      annotations=annotations, gpu_forward=False)
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output / "paired_preflight.json", result)
        print(json.dumps(result), flush=True)
        return
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_device = 0 if torch.cuda.device_count() == 1 else local_rank
    torch.cuda.set_device(local_device)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=12),
                                device_id=torch.device(f"cuda:{local_device}"))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world_size != args.expected_world_size or not 0 <= local_rank < world_size:
        raise ValueError(f"Expected {args.expected_world_size} one-node ranks; got world={world_size}, local_rank={local_rank}")
    if int(os.environ.get("LOCAL_WORLD_SIZE", world_size)) != world_size:
        raise ValueError("This entry supports one node with every rank local")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = None
    startup = [None]
    if rank == 0:
        try:
            lock = (output / ".evaluation.lock").open("a")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            plans, annotations, image_pairs = make_plans(args)
            settings = protocol(args, annotations)
            settings["world_size"] = world_size
            settings["shard_rule"] = f"sample index % {world_size} per split"
            protocol_path = output / "protocol.json"
            if protocol_path.exists():
                previous = json.loads(protocol_path.read_text())
                if previous != settings:
                    raise ValueError("Protocol mismatch; refusing to reuse RealVLG RGB-T output")
            elif list(output.rglob("*_predictions.jsonl")):
                raise ValueError("Prediction shards exist without a protocol")
            else:
                atomic_json(protocol_path, settings)
            startup[0] = dict(ok=True, plan_count=len(plans), annotations=annotations,
                              protocol_sha256=sha256(protocol_path), image_count=len(image_pairs))
            print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions, "
                  f"{len(image_pairs)} paired images; {world_size} ranks", flush=True)
        except Exception as exc:
            startup[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(startup, src=0)
    if not startup[0]["ok"]:
        raise RuntimeError(startup[0]["error"])
    if rank != 0:
        plans, _, image_pairs = make_plans(args, verify_headers=False)
    shard_root = output / "shards" / str(rank)
    shard_root.mkdir(parents=True, exist_ok=True)
    rank_lock = (shard_root / ".evaluation.lock").open("a")
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    runtime = None
    totals = 0
    for dataset, split, expected, full_size in plans:
        assigned = [row for row in expected if row["index"] % world_size == rank]
        path = shard_root / dataset / f"{split}_predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True)
        verify_shard_rows(rows, expected, path)
        print(f"[GPU{local_rank}] {dataset}/{split}: resuming {len(rows)}/{len(assigned)} "
              f"(index % {world_size} == {rank})", flush=True)
        if len(rows) < len(assigned) and runtime is None:
            runtime = Runtime(f"cuda:{local_device}")
            atomic_json(shard_root / "runtime.json", dict(
                python=sys.executable, torch=torch.__version__, device=f"cuda:{local_device}",
                parameters=sum(parameter.numel() for parameter in runtime.model.parameters()),
                trainable_parameters=sum(parameter.numel() for parameter in runtime.model.parameters() if parameter.requires_grad),
                loading=runtime.loading, attention="official FlashAttention2",
                actual_gpu_count=1, rank=rank, world_size=world_size, distributed_inference=True))
        with path.open("a", encoding="utf8") as stream:
            for offset in range(len(rows), len(assigned)):
                meta = assigned[offset]
                rgb_path, thermal_path = map(Path, image_pairs[meta["filename"]])
                with Image.open(rgb_path) as image:
                    width, height = image.size
                thermal, thermal_mode = read_thermal(thermal_path)
                torch.cuda.synchronize(local_device)
                started = time.perf_counter()
                result = runtime(rgb_path, thermal, meta["caption"].strip())
                torch.cuda.synchronize(local_device)
                elapsed = time.perf_counter() - started
                if (result["width"], result["height"]) != (width, height):
                    raise ValueError("RealVLG result geometry differs from original RGB image")
                pred = result["pred_xyxy"]
                iou = float(box_iou_float32(pred, meta["gt_xyxy"])) if pred is not None else 0.0
                row = dict(meta)
                row.update(result)
                row.update(iou=iou, thermal_mode=thermal_mode,
                           predictor_seconds=elapsed, fusion="A+B", rank=rank)
                append_row(stream, row)
                rows.append(row)
                verify_shard_rows([row], [meta], path)
                if len(rows) == 1:
                    atomic_json(shard_root / "first_fusion_audit.json", runtime.last_fusion_audit)
                if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(assigned):
                    current = summary(rows, full_size, len(assigned))
                    print(f"[GPU{local_rank}] {dataset}/{split} {len(rows)}/{len(assigned)} "
                          f"Acc50={100*current['acc50']:.2f} Acc70={100*current['acc70']:.2f} "
                          f"invalid={current['invalid']}", flush=True)
        totals += len(rows)
    atomic_json(shard_root / "complete.json", dict(rank=rank, records=totals, complete=True))
    dist.barrier(device_ids=[local_device])
    merge_result = [None]
    if rank == 0:
        try:
            merge_shards(output, plans, world_size)
            merge_result[0] = dict(ok=True)
        except Exception as exc:
            merge_result[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(merge_result, src=0)
    if not merge_result[0]["ok"]:
        raise RuntimeError("RGB-T shard merge failed: " + merge_result[0]["error"])
    if rank == 0:
        print(f"RealVLG-R1 RGB-T {world_size}-rank inference and merge complete", flush=True)
    if lock is not None:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_UN)
    rank_lock.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
