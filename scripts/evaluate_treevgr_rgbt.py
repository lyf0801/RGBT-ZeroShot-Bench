#!/usr/bin/env python3
"""TreeVGR single-GPU RGB-T REC with frozen native visual-feature addition."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from treevgr_rec_policy import (AUTHOR_REVISION, COORDINATES, GENERATION, PROCESSOR,
                                SELECTION, SYSTEM_PROMPT, TASK_TEMPLATE,
                                parse_first_final_box, task_prompt)
from verify_mllm_zero_shot import box_iou_float32

CHECKPOINT = ROOT / "checkpoints/treevgr-7b"
DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
SOURCE_FILES = ("evaluate_treevgr_rgbt.py", "treevgr_rgbt_runtime.py",
                "treevgr_rec_policy.py", "treevgr_rec_runtime.py",
                "datasets/rgbt_grounding.py", "scripts/rexseek_resume.py")
IDENTITY_FIELDS = ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_image(path, home):
    path = Path(path)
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


def read_rgb(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(array)


def read_thermal(path):
    with Image.open(path) as image:
        mode = image.mode
        array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError(f"Thermal input must be stored uint8, got {mode}/{array.dtype}/{array.shape}: {path}")
    return np.ascontiguousarray(np.repeat(array[..., None], 3, axis=2)), mode


def gt_box(record):
    x, y, width, height = map(float, record[2])
    if not all(math.isfinite(value) for value in (x, y, width, height)) or width <= 0 or height <= 0:
        raise ValueError("Invalid GT annotation")
    return [x, y, x + width, y + height]


def identity(dataset, split, index, record):
    return dict(dataset=dataset, split=split, index=index, filename=str(record[0]),
                caption=str(record[3]), gt_xyxy=gt_box(record), input_modality="RGB+T")


def seed_for(dataset, split, index, caption):
    value = json.dumps([2026, "treevgr", dataset, split, index, caption], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "big")


def build_plans(args, check_headers):
    plans, annotation_hashes, pairs = [], {}, {}
    modes = {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full_count = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                meta = identity(dataset, split, index, record)
                if not meta["caption"].strip():
                    raise ValueError(f"Empty expression: {annotation}:{index}")
                expected.append(meta)
                if meta["filename"] not in pairs:
                    rgb = resolve_image(args.data_root / "rgbtvg/rgbtvg-images/all/rgb" / meta["filename"], args.home)
                    thermal = resolve_image(args.data_root / "rgbtvg/rgbtvg-images/all/ir" / meta["filename"], args.home)
                    pairs[meta["filename"]] = (rgb, thermal)
            annotation_hashes[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, expected, full_count))
    if check_headers:
        for filename, (rgb_path, thermal_path) in pairs.items():
            with Image.open(rgb_path) as rgb_image:
                rgb_size = rgb_image.size
            with Image.open(thermal_path) as thermal_image:
                thermal_size, mode = thermal_image.size, thermal_image.mode
            if rgb_size != thermal_size:
                raise ValueError(f"RGB/T geometry mismatch for {filename}: {rgb_size} vs {thermal_size}")
            if mode not in ("L", "RGB", "RGBA"):
                raise ValueError(f"Unsupported thermal image mode {mode}: {thermal_path}")
            modes[mode] = modes.get(mode, 0) + 1
    return plans, annotation_hashes, pairs, modes


def protocol(args, annotation_hashes):
    manifest_path = CHECKPOINT / "integrity_verified.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("repo"), manifest.get("revision")) != (
            "HaochenWang/TreeVGR-7B", "5c8b749d6ff99e916c16ad6543f36c5342ad9214"):
        raise ValueError("Pinned TreeVGR checkpoint provenance mismatch")
    for name, digest in manifest.get("sha256", {}).items():
        if sha256(CHECKPOINT / name) != digest:
            raise ValueError("TreeVGR checkpoint SHA256 mismatch: " + name)
    return dict(version=1, model="TreeVGR-7B", author_revision=AUTHOR_REVISION,
        checkpoint_manifest_sha256=sha256(manifest_path), checkpoint_sha256=manifest["sha256"],
        source_sha256={name: sha256(ROOT / "scripts" / name) if "/" not in name else sha256(ROOT / name)
                       for name in SOURCE_FILES},
        input_modality="RGB+T", thermal="original stored uint8 first channel repeated3; no normalization/windowing/pseudocolor",
        preprocessing="same frozen official AutoProcessor applied independently to original-resolution RGB and repeated-channel T",
        fusion="native Qwen2.5-VL complete visual encoder and merger independently encode both inputs; raw corresponding projected token sum A+B before native image-placeholder scatter",
        fusion_operator="A+B", system_prompt=SYSTEM_PROMPT, task_template=TASK_TEMPLATE,
        expression_policy="verbatim source expression", selection=SELECTION,
        generation=GENERATION, processor=PROCESSOR, coordinates=COORDINATES,
        precision="BF16, no quantization", attention="flash_attention_2; CUDA_LAUNCH_BLOCKING=1 inherited from TreeVGR recovery launcher; exclude timing from efficiency comparisons",
        datasets=args.datasets, splits=args.splits, limit=args.limit,
        annotations_sha256=annotation_hashes, data_root=str(args.data_root.resolve()),
        device=args.device, single_process=True, world_size=1,
        runtime_versions={name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "Pillow", "numpy", "qwen-vl-utils")},
        scope="project-defined frozen-weight RGB-T adaptation; not author-native RGB-T")


def summary(rows, full_count, selected_count):
    count = len(rows)
    return dict(n=count, full_split_n=full_count, selected_n=selected_count,
        complete=count == full_count, selected_complete=count == selected_count,
        correct50=sum(row["iou"] >= .5 for row in rows),
        correct70=sum(row["iou"] >= .7 for row in rows),
        invalid=sum(row["pred_xyxy"] is None for row in rows),
        acc50=sum(row["iou"] >= .5 for row in rows) / max(count, 1),
        acc70=sum(row["iou"] >= .7 for row in rows) / max(count, 1),
        mean_iou=sum(row["iou"] for row in rows) / max(count, 1))


def verify_rows(rows, expected, path):
    if len(rows) > len(expected):
        raise ValueError("Too many cached rows: " + str(path))
    for position, row in enumerate(rows):
        meta = expected[position]
        if any(row.get(key) != meta[key] for key in IDENTITY_FIELDS):
            raise ValueError(f"Cached identity mismatch: {path}:{position}")
        if row.get("query") != task_prompt(meta["caption"]):
            raise ValueError(f"Cached task prompt mismatch: {path}:{position}")
        audit = row.get("fusion_audit", {})
        if any(audit.get(key) != 1 for key in ("rgb_encoder_calls", "thermal_encoder_calls", "fusion_calls",
                                                "language_prefill_calls", "decoder_prefill_calls")):
            raise ValueError(f"Cached TreeVGR fusion call counts mismatch: {path}:{position}")
        if not all(audit.get(key) for key in ("raw_sum_exact", "actual_language_inputs_exact",
                                               "native_text_slots_retained", "native_mrope_positions_exact",
                                               "actual_first_decoder_inputs_exact")):
            raise ValueError(f"Cached TreeVGR fused-consumer evidence missing: {path}:{position}")
        parsed = parse_first_final_box(row.get("response"), row["width"], row["height"],
                                       row["processed_size"][0], row["processed_size"][1])
        if any(row.get(key) != value for key, value in parsed.items()):
            raise ValueError(f"Cached TreeVGR first-final-box parse differs: {path}:{position}")
        score = float(box_iou_float32(row["pred_xyxy"], meta["gt_xyxy"])) if row["pred_xyxy"] is not None else 0.
        if abs(score - float(row.get("iou", -1))) > 1e-6:
            raise ValueError(f"Cached FP32 IoU mismatch: {path}:{position}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
    data = home / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    parser.add_argument("--data-root", type=Path, default=data / "image_data")
    parser.add_argument("--split-root", type=Path, default=data / "ref_data_shuffled")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/custom_official_rgbt/treevgr/full")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.home = home
    args.output = args.output.absolute()
    run_root = ROOT / "runs/custom_official_rgbt/treevgr"
    if not args.output.resolve().is_relative_to(run_root.resolve()):
        parser.error("TreeVGR RGB-T output must remain under " + str(run_root))
    if args.limit is not None and (args.limit <= 0 or args.output.name == "full"):
        parser.error("A positive --limit requires a separate diagnostic output directory")
    if args.log_interval <= 0 or len(set(args.datasets)) != len(args.datasets) or len(set(args.splits)) != len(args.splits):
        parser.error("Invalid log interval or duplicate datasets/splits")
    if any(args.output.resolve().is_relative_to((ROOT / "runs" / name).resolve())
           for name in ("custom_official_rgb", "custom_official_t")):
        parser.error("RGB/T single-modality outputs are protected")

    plans, annotation_hashes, pairs, thermal_modes = build_plans(args, check_headers=True)
    print(f"Preflight passed: {len(plans)} splits, {sum(len(item[3]) for item in plans)} expressions, "
          f"{len(pairs)} paired images; thermal modes={thermal_modes}", flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TreeVGR RGB-T evaluation")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = protocol(args, annotation_hashes)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if not args.resume:
            raise FileExistsError("Use --resume to continue existing TreeVGR RGB-T output")
        if json.loads(protocol_path.read_text()) != spec:
            raise ValueError("TreeVGR RGB-T protocol mismatch; refusing mixed results")
    elif any(path.name != ".evaluation.lock" for path in args.output.iterdir()):
        raise ValueError("Nonempty TreeVGR RGB-T output has no protocol")
    else:
        atomic_json(protocol_path, spec)

    from treevgr_rgbt_runtime import Runtime
    runtime = None
    metrics = {}
    total_rows = 0
    tmpdir = ROOT / "runs/task_tmp/treevgr_rgbt"
    tmpdir.mkdir(parents=True, exist_ok=True)
    for dataset, split, records, expected, full_count in plans:
        path = args.output / dataset / f"{split}_predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=False)
        verify_rows(rows, expected, path)
        print(f"{dataset}/{split}: resuming {len(rows)}/{len(expected)}", flush=True)
        if len(rows) < len(expected) and runtime is None:
            runtime = Runtime(CHECKPOINT, args.device)
            atomic_json(args.output / "loading_info.json", runtime.loading)
            atomic_json(args.output / "runtime.json", dict(
                python=sys.executable, torch=torch.__version__, device=args.device,
                actual_gpu_count=1, distributed=False,
                parameters=sum(parameter.numel() for parameter in runtime.model.parameters()),
                trainable_parameters=sum(parameter.numel() for parameter in runtime.model.parameters()
                                         if parameter.requires_grad),
                attention="native FlashAttention2; CUDA_LAUNCH_BLOCKING=1 recovery setting"))
            print("TreeVGR RGB-T loaded: frozen complete Qwen2.5-VL vision+merger A+B; "
                  "author system/generation, project single-target USER; single GPU", flush=True)
        started = time.perf_counter()
        with path.open("a", encoding="utf-8") as stream:
            for position in range(len(rows), len(expected)):
                meta = expected[position]
                rgb_path, thermal_path = pairs[meta["filename"]]
                rgb_pixels = read_rgb(rgb_path)
                thermal_pixels, thermal_mode = read_thermal(thermal_path)
                if rgb_pixels.shape != thermal_pixels.shape:
                    raise ValueError("RGB/T decoded pixel geometry differs: " + meta["filename"])
                seed = seed_for(dataset, split, meta["index"], meta["caption"])
                torch.cuda.synchronize(args.device)
                sample_started = time.perf_counter()
                result = runtime(rgb_path, thermal_pixels, meta["caption"], seed)
                torch.cuda.synchronize(args.device)
                pred = result["pred_xyxy"]
                score = float(box_iou_float32(pred, meta["gt_xyxy"])) if pred is not None else 0.
                row = dict(meta, **result, width=int(rgb_pixels.shape[1]), height=int(rgb_pixels.shape[0]),
                           iou=score, seed=seed, thermal_mode=thermal_mode,
                           rgb_pixels_sha256=hashlib.sha256(rgb_pixels.tobytes()).hexdigest(),
                           thermal_pixels_sha256=hashlib.sha256(thermal_pixels.tobytes()).hexdigest(),
                           predictor_seconds=time.perf_counter() - sample_started, fusion="A+B")
                verify_rows([row], [meta], path)
                append_row(stream, row)
                rows.append(row)
                if len(rows) == 1:
                    atomic_json(args.output / "first_fusion_audit.json", result["fusion_audit"])
                if len(rows) == 1 or len(rows) % args.log_interval == 0 or len(rows) == len(expected):
                    current = summary(rows, full_count, len(expected))
                    print(f"{dataset}/{split} {len(rows)}/{len(expected)} "
                          f"Acc50={100*current['acc50']:.2f} Acc70={100*current['acc70']:.2f} "
                          f"invalid={current['invalid']} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = summary(rows, full_count, len(expected)) | {
            "prediction_file": str(path.relative_to(ROOT))}
        total_rows += len(rows)
        atomic_json(args.output / "metrics.json", metrics)
    atomic_json(args.output / "complete.json", dict(
        complete=all(value["complete"] for splits in metrics.values() for value in splits.values()),
        selected_complete=True, records=total_rows, actual_gpu_count=1, distributed=False,
        protocol_sha256=sha256(protocol_path)))
    print("TreeVGR RGB-T selected evaluation complete: " + str(args.output / "metrics.json"), flush=True)


if __name__ == "__main__":
    main()
