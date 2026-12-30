#!/usr/bin/env python3
"""Eight-rank Rex-Omni RGB-T inference; split-local index modulo sharding."""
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

import torch
import torch.distributed as dist
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "vendor")]
from datasets.rgbt_grounding import split_path
from realvlgr1_thermal_pixels import resolve_image, thermal_image
from rexomni_rgbt_runtime import Runtime, first_box, gt_box
from rex_omni.parser import parse_prediction
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rgb_path(root, filename):
    path = root / "rgbtvg/rgbtvg-images/all/rgb" / filename
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = "../../"
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def plans(args):
    result, annotations, pairs = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                if not str(record[3]).strip():
                    raise ValueError(f"Empty expression: {annotation}:{index}")
                filename = str(record[0])
                if filename not in pairs:
                    rgb = rgb_path(args.data_root, filename)
                    thermal = resolve_image(args.data_root, filename)
                    with Image.open(rgb) as r, Image.open(thermal) as t:
                        if r.size != t.size:
                            raise ValueError(f"RGB/T geometry differs: {filename}")
                    pairs[filename] = (str(rgb), str(thermal))
                expected.append(dict(dataset=dataset, split=split, index=index,
                                     filename=filename, caption=str(record[3]),
                                     gt_xyxy=gt_box(record), input_modality="RGB+T"))
            result.append((dataset, split, expected, full))
            annotations[f"{dataset}/{split}"] = sha(annotation)
    return result, annotations, pairs


def summary(rows, full_size, selected_size):
    ious = [float(row["iou"]) for row in rows]
    return dict(n=len(rows), full_split_n=full_size, selected_n=selected_size,
                complete=len(rows) == full_size, selected_complete=len(rows) == selected_size,
                correct50=sum(x >= .5 for x in ious), correct70=sum(x >= .7 for x in ious),
                invalid=sum(row.get("pred_xyxy") is None for row in rows),
                multi_box=sum(len(row.get("all_canvas_boxes", [])) > 1 for row in rows),
                acc50=sum(x >= .5 for x in ious) / max(len(rows), 1),
                acc70=sum(x >= .7 for x in ious) / max(len(rows), 1),
                mean_iou=sum(ious) / max(len(rows), 1))


def write_jsonl(path, rows):
    tmp = path.with_name(path.name + ".merge.tmp")
    with tmp.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def verify_rows(rows, expected, path, rank, world):
    assigned = [x for x in expected if x["index"] % world == rank]
    if len(rows) > len(assigned):
        raise ValueError(f"Too many cached shard rows: {path}")
    for pos, row in enumerate(rows):
        meta = assigned[pos]
        for key in ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality"):
            if row.get(key) != meta[key]:
                raise ValueError(f"Shard resume identity mismatch: {path}:{pos}")
        expected_prompt = f"Detect {meta['caption']}. Output the bounding box coordinates in [x0, y0, x1, y1] format."
        if row.get("prompt") != expected_prompt or row.get("fusion") != "A+B":
            raise ValueError(f"Cached Rex-Omni prompt/fusion differs: {path}:{pos}")
        if row.get("rank") != rank or row.get("input_modality") != "RGB+T":
            raise ValueError(f"Cached shard rank/modality differs: {path}:{pos}")
        parsed = parse_prediction(row.get("raw_answer", ""), row["width"], row["height"], "detection")
        pred_check, boxes_check, error_check = first_box(parsed, row["width"], row["height"])
        if (row.get("pred_xyxy") != pred_check or row.get("all_canvas_boxes") != boxes_check
                or row.get("parse_error") != error_check):
            raise ValueError(f"Cached native first-box parse differs: {path}:{pos}")
        audit = row.get("fusion_audit", {})
        if any(not audit.get(key) for key in (
                "raw_sum_exact", "actual_language_inputs_exact", "native_mrope_exact",
                "native_attention_mask_exact", "actual_first_decoder_inputs_exact")):
            raise ValueError(f"Missing cached actual fusion-consumer audit: {path}:{pos}")
        if any(audit.get(key) != 1 for key in (
                "rgb_calls", "thermal_calls", "fusion_calls", "language_prefill_calls",
                "decoder_prefill_calls")):
            raise ValueError(f"Unexpected cached fusion call count: {path}:{pos}")
        pred = row.get("pred_xyxy")
        if pred is not None and (len(pred) != 4 or not all(math.isfinite(x) for x in pred)
                                 or pred[2] <= pred[0] or pred[3] <= pred[1]):
            raise ValueError(f"Invalid cached first box: {path}:{pos}")
        score = float(box_iou_float32(pred, meta["gt_xyxy"])) if pred is not None else 0.0
        if not math.isfinite(row.get("iou", float("nan"))) or abs(float(row["iou"]) - score) > 1e-6:
            raise ValueError(f"Cached IoU mismatch: {path}:{pos}")


def merge(output, all_plans, world):
    metrics = {}
    for dataset, split, expected, full in all_plans:
        merged, seen = [], set()
        for rank in range(world):
            path = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"
            rows = read_rows(path, repair_tail=False)
            verify_rows(rows, expected, path, rank, world)
            assigned = [x for x in expected if x["index"] % world == rank]
            if len(rows) != len(assigned):
                raise ValueError(f"Incomplete shard {rank}: {dataset}/{split} {len(rows)}/{len(assigned)}")
            for row in rows:
                if row["index"] in seen:
                    raise ValueError(f"Duplicate index during merge: {dataset}/{split}/{row['index']}")
                seen.add(row["index"]); merged.append(row)
        if len(seen) != len(expected):
            raise ValueError(f"Missing indices during merge: {dataset}/{split}")
        merged.sort(key=lambda x: x["index"])
        destination = output / dataset / f"{split}_predictions.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True); write_jsonl(destination, merged)
        metrics.setdefault(dataset, {})[split] = summary(merged, full, len(expected)) | {"prediction_file": str(destination)}
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "complete.json", dict(complete=all(v["complete"] for d in metrics.values() for v in d.values()),
                                               records=sum(v["n"] for d in metrics.values() for v in d.values()),
                                               world_size=world, sharding=f"index % {world} per split"))


def main():
    p = argparse.ArgumentParser()
    data = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1]))) / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    p.add_argument("--model-id", type=Path, default=ROOT / "checkpoints/rex-omni")
    p.add_argument("--data-root", type=Path, default=data / "image_data")
    p.add_argument("--split-root", type=Path, default=data / "ref_data_shuffled")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--limit", type=int); p.add_argument("--expected-world-size", type=int, default=8)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0: p.error("--limit must be positive")
    if args.expected_world_size not in (2, 8): p.error("expected world size must be 2 or 8")
    if args.output.name == "full" and (args.limit is not None or args.expected_world_size != 8):
        p.error("Canonical full requires all expressions and eight ranks")
    if any(args.output.resolve().is_relative_to((ROOT / "runs" / name).resolve())
           for name in ("custom_official_rgb", "custom_official_t")):
        p.error("RGB and T single-modal outputs are protected")
    if args.check_only:
        if int(os.environ.get("RANK", "0")) != 0:
            return
        all_plans, annotations, pairs = plans(args)
        integrity = json.loads((args.model_id / "integrity_verified.json").read_text())
        for filename, expected_sha in integrity["sha256"].items():
            if sha(args.model_id / filename) != expected_sha:
                raise ValueError("Checkpoint checksum mismatch: " + filename)
        print(json.dumps(dict(splits=len(all_plans), records=sum(len(x[2]) for x in all_plans),
                              paired_images=len(pairs), checkpoint_sha256_passed=True,
                              gpu_forward=False)), flush=True)
        return
    rank = int(os.environ.get("RANK", "0")); local = int(os.environ.get("LOCAL_RANK", rank))
    device = 0 if torch.cuda.device_count() == 1 else local; torch.cuda.set_device(device)
    if int(os.environ.get("LOCAL_WORLD_SIZE", args.expected_world_size)) != args.expected_world_size:
        raise ValueError("Use one node with all ranks local")
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    world = dist.get_world_size()
    if world != args.expected_world_size: raise ValueError(f"Expected {args.expected_world_size} ranks, got {world}")
    all_plans, annotations, pairs = plans(args)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    lock = None
    startup = [None]
    if rank == 0:
        try:
            lock = (output / ".evaluation.lock").open("a")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            integrity_path = args.model_id / "integrity_verified.json"
            integrity = json.loads(integrity_path.read_text())
            if integrity.get("repo") != "IDEA-Research/Rex-Omni":
                raise ValueError("Unexpected Rex-Omni checkpoint provenance")
            for filename, expected_sha in integrity["sha256"].items():
                if sha(args.model_id / filename) != expected_sha:
                    raise ValueError("Checkpoint checksum mismatch: " + filename)
            source_files = [Path(__file__), ROOT / "scripts/rexomni_rgbt_runtime.py",
                            ROOT / "scripts/realvlgr1_thermal_pixels.py",
                            ROOT / "scripts/rexseek_resume.py",
                            ROOT / "scripts/verify_mllm_zero_shot.py"]
            source_files += sorted((ROOT / "vendor/rex_omni").glob("*.py"))
            protocol = dict(model="IDEA-Research/Rex-Omni", checkpoint_revision=integrity.get("revision"),
                            checkpoint_integrity_sha256=sha(integrity_path),
                            checkpoint_files=integrity.get("sha256"),
                            source_provenance=json.loads((ROOT / "vendor/rex_omni/PROVENANCE.json").read_text()),
                            source_files={str(path.relative_to(ROOT)): sha(path) for path in source_files},
                            input_modality="RGB+T",
                            task="Detect {expression}. Output the bounding box coordinates in [x0, y0, x1, y1] format.",
                            system="You are a helpful assistant", selection="first native parsed box; no union/no GT",
                            preprocessing="native Rex-Omni smart_resize on original RGB and uint8 first thermal channel repeated3",
                            fusion="frozen native Qwen2.5-VL visual output RGB + T before original language scatter",
                            operator="elementwise raw A+B; no new layer/normalization/dimension change",
                            generation=dict(max_tokens=512, temperature=0, top_p=1, top_k=0, repetition_penalty=1.05,
                                            do_sample=False, use_cache=True), precision="BF16; SDPA; unquantized",
                            coordinate_units="native 0..999 bins mapped to original pixels", sharding=f"index % {world} per split",
                            versions={name: importlib.metadata.version(name) for name in
                                      ("torch", "transformers", "qwen-vl-utils", "numpy", "Pillow", "accelerate")},
                            checkpoint_metadata={path.name: sha(path) for path in sorted(args.model_id.glob("*.json"))},
                            seed=2026, input_expression="verbatim original annotation; no lower/strip/whitespace rewrite",
                            world_size=world, annotations=annotations,
                            data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
                            datasets=args.datasets, splits=args.splits, limit=args.limit)
            protocol_path = output / "protocol.json"
            if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
                raise ValueError("Protocol mismatch; refusing to mix Rex-Omni RGB-T outputs")
            if not protocol_path.exists() and list(output.rglob("*_predictions.jsonl")):
                raise ValueError("Prediction files exist without an RGB-T protocol")
            if not protocol_path.exists(): atomic_json(protocol_path, protocol)
            startup[0] = dict(ok=True)
            print(f"Preflight passed: {len(all_plans)} splits, {sum(len(x[2]) for x in all_plans)} expressions, "
                  f"{len(pairs)} paired images; checkpoint SHA256 verified; {world} ranks", flush=True)
        except Exception as exc:
            startup[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(startup, src=0)
    if not startup[0]["ok"]:
        raise RuntimeError(startup[0]["error"])
    runtime = None
    rank_root = output / "shards" / str(rank); rank_root.mkdir(parents=True, exist_ok=True)
    rank_lock = (rank_root / ".evaluation.lock").open("a")
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    for dataset, split, expected, full in all_plans:
        assigned = [x for x in expected if x["index"] % world == rank]
        path = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True); verify_rows(rows, expected, path, rank, world)
        print(f"[GPU{local}] {dataset}/{split}: resuming {len(rows)}/{len(assigned)} (index % {world} == {rank})", flush=True)
        if len(rows) < len(assigned) and runtime is None:
            runtime = Runtime(args.model_id, f"cuda:{device}")
            atomic_json(rank_root / "runtime.json", dict(
                python=sys.executable, torch=torch.__version__, rank=rank,
                world_size=world, device=device,
                parameters=sum(x.numel() for x in runtime.model.parameters()),
                trainable_parameters=sum(x.numel() for x in runtime.model.parameters() if x.requires_grad),
                attention="SDPA", precision="BF16"))
        with path.open("a", encoding="utf8") as stream:
            for pos in range(len(rows), len(assigned)):
                meta = assigned[pos]; rgb, thermal = map(Path, pairs[meta["filename"]])
                thermal_pil, thermal_sha = thermal_image(thermal)
                started = time.perf_counter(); result = runtime(rgb, thermal_pil, meta["caption"]); torch.cuda.synchronize(device)
                pred = result["pred_xyxy"]; iou = float(box_iou_float32(pred, meta["gt_xyxy"])) if pred is not None else 0.0
                row = dict(meta, **result, iou=iou, thermal_mode="RGB-repeat3", predictor_seconds=time.perf_counter()-started,
                           rank=rank, fusion="A+B")
                if row["thermal_pixels_sha256"] != thermal_sha:
                    raise ValueError("Thermal pixels changed between loader and visual runtime")
                verify_rows([row], [meta], path, rank, world)
                append_row(stream, row); rows.append(row)
                if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(assigned):
                    s = summary(rows, full, len(assigned)); print(f"[GPU{local}] {dataset}/{split} {len(rows)}/{len(assigned)} Acc50={100*s['acc50']:.2f} Acc70={100*s['acc70']:.2f} invalid={s['invalid']}", flush=True)
        atomic_json(path.parent / "complete.json", dict(rank=rank, records=len(rows), complete=len(rows)==len(assigned)))
    dist.barrier()
    merge_status = [None]
    if rank == 0:
        try:
            merge(output, all_plans, world)
            merge_status[0] = dict(ok=True)
            print(f"Rex-Omni RGB-T {world}-rank merge complete", flush=True)
        except Exception as exc:
            merge_status[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(merge_status, src=0)
    if not merge_status[0]["ok"]:
        raise RuntimeError("Rex-Omni RGB-T merge failed: " + merge_status[0]["error"])
    dist.barrier()
    if lock is not None: fcntl.flock(lock.fileno(), fcntl.LOCK_UN); lock.close()
    rank_lock.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
