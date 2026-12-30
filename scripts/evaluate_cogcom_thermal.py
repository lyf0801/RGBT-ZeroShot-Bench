#!/usr/bin/env python3
"""Resumable single-GPU thermal-only evaluation using unchanged official CogCoM-grounding-17B inference."""
import argparse
import fcntl
import json
import os
import hashlib
import tempfile
from collections import Counter
import numpy as np
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from cogcom_data_zenith import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
from cogcom_integrity_zenith import verify, sha256, REPO as MODEL_REPO, REVISION as MODEL_REVISION, SOURCE_REVISION
from cogcom_runtime_zenith import parse_boxes
DATA_HOME = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
DATA = DATA_HOME / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def resolve_image(path):
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            relocated = DATA_HOME/target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def thermal_triplicate(path):
    with Image.open(path) as image:
        mode = image.mode
        if mode not in ('L', 'RGB', 'RGBA'):
            raise ValueError(f'Unsupported stored thermal mode {mode}: {path}')
        pixels = np.asarray(image)
    channel = pixels[..., 0] if pixels.ndim == 3 else pixels
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError(f'Expected original uint8 thermal first channel: {path}; no implicit bit-depth conversion')
    return np.ascontiguousarray(np.repeat(channel[..., None], 3, axis=2)), mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "checkpoints/cogcom-grounding-17b")
    parser.add_argument("--data-root", type=Path, default=DATA/"image_data")
    parser.add_argument("--split-root", type=Path, default=DATA/"ref_data_shuffled")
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
    if args.num_shards != 1 or args.shard_id != 0:
        parser.error("This thermal entry uses one GPU and one process")
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT/"runs/custom_official_rgb").resolve()):
        parser.error("Thermal evaluation cannot write into historical RGB outputs")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    torch.manual_seed(2026)
    integrity = verify(args.model, ROOT)

    plans, annotation_hashes, image_paths = [], {}, {}
    image_root = args.data_root / "rgbtvg/rgbtvg-images/all"
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            total = len(records)
            if args.limit:
                records = records[:args.limit]
            records = records[args.shard_id::args.num_shards]
            for record in records:
                filename = str(record[0])
                if filename not in image_paths:
                    image_paths[filename] = (resolve_image(image_root/"ir"/filename),resolve_image(image_root/"rgb"/filename))
                if not str(record[3]).strip():
                    raise ValueError(f"Empty referring expression in {annotation}")
            annotation_hashes[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, total))
    modes, dimensions = Counter(), Counter()
    for filename, (thermal_path, rgb_path) in image_paths.items():
        with Image.open(thermal_path) as image:
            size, mode = image.size, image.mode
            if mode not in ('L','RGB','RGBA'):
                raise ValueError(f'Unsupported stored thermal mode {mode}: {thermal_path}')
        # RGB pixels never enter CogCoM; only paired image dimensions are read.
        with Image.open(rgb_path) as image:
            if image.size != size:
                raise ValueError(f'Unaligned RGB/T dimensions for {filename}: {size} vs {image.size}')
        modes[mode] += 1; dimensions[str(size)] += 1
    audit = dict(input_modality='T',representation='first_channel_repeat3_uint8',
        splits=len(plans),records=sum(len(p[2]) for p in plans),unique_images=len(image_paths),
        thermal_storage_modes=dict(modes),dimensions=dict(dimensions),paired_dimensions_verified=True)
    print(f'Preflight passed: {len(plans)} splits, {audit["records"]} records, {len(image_paths)} unique thermal images; modes={dict(modes)}',flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output exists: {args.output}; use --resume")
    lock = (args.output / ".evaluation.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(args.output/"thermal_preflight.json",audit)
        if args.check_only:
            return
        runtime_path = ROOT / "scripts/cogcom_runtime_zenith.py"
        import importlib.metadata
        from cogcom_runtime_zenith import PROMPT
        settings = dict(model=MODEL_REPO,model_revision=MODEL_REVISION,integrity=integrity,
            source_revision=SOURCE_REVISION,
            author_inference_source="vendor/CogCoM_zenith/cogcom/demo/cli_demo_sat.py",
            category="specialist visual grounding MLLM; CogCoM-grounding-17B",
            modality="T only",thermal_representation="first_channel_repeat3_uint8",
            image_policy="original uint8 thermal first channel repeated3; no external resize, equalization, pseudocolor or normalization",
            preprocessing="original thermal repeated3 -> official BlipImageEvalProcessor(490); bicubic resize and CLIP normalization",
            prompt=PROMPT,
            decoding=dict(dtype="BF16, official SAT --bf16",max_length=2048,top_p=0.4,top_k=1,temperature=0.8,repetition_penalty=1.2,add_preprompt=False,no_prompt=False,english=True,parse_result=False),
            selection="first explicit double-bracket box, fixed 0..1000 scale to original image; invalid first box remains a miss; no GT selection",
            parser_boundary="first-box selection and invalid-box accounting are benchmark interface decisions; official generation/model/preprocessing unchanged",
            versions={name:importlib.metadata.version(name) for name in ("torch","torchvision","transformers","SwissArmyTransformer","xformers","Pillow")},
            annotations=annotation_hashes,evaluator_sha256=sha256(Path(__file__).resolve()),runtime_sha256=sha256(runtime_path),
            verifier_sha256=sha256(ROOT/"scripts/cogcom_integrity_zenith.py"),
            bootstrap_sha256=sha256(ROOT/"scripts/cogcom_thermal_bootstrap_zenith.py"),
            data_root=str(args.data_root.resolve()),split_root=str(args.split_root.resolve()),datasets=args.datasets,splits=args.splits,
            limit=args.limit,num_shards=args.num_shards,shard_id=args.shard_id,seed=2026,
            metric="continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7; invalid predictions remain in denominator")
        protocol_path = args.output / "protocol.json"
        if protocol_path.exists():
            old = json.loads(protocol_path.read_text())
            if old != settings:
                raise ValueError("Protocol mismatch; resume only with identical inputs")
        else:
            atomic_json(protocol_path, settings)

        thermal_temp = tempfile.TemporaryDirectory(prefix="cogcom_t_",dir=os.environ.get("TMPDIR"))
        thermal_input = Path(thermal_temp.name)/"thermal_input.png"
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
                if row.get('input_modality') != 'T' or row.get('thermal_representation') != 'first_channel_repeat3_uint8':
                    raise ValueError(f'Resume modality mismatch at {pred_path}:{i}')
                parsed = parse_boxes(row.get('response', ''), row['width'], row['height'])
                for key in ('pred_xyxy','candidate_boxes','normalized_boxes'):
                    if row.get(key) != parsed[key]:
                        raise ValueError(f'Resume parsing mismatch at {pred_path}:{i}: {key}')
                pred = row.get("pred_xyxy")
                iou = box_iou_float32(pred, gt) if pred else 0.0
                if abs(iou-row['iou']) > 1e-5:
                    raise ValueError(f'Resume IoU mismatch at {pred_path}:{i}')
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(pred is None); multiple += int(len(row.get("candidate_boxes", [])) > 1); iou_sum += iou
            if n < len(records) and runtime is None:
                from cogcom_runtime_zenith import Runtime
                runtime = Runtime(args.model, args.device, ROOT)
                atomic_json(args.output / "loading_info.json", runtime.loading)
                atomic_json(args.output/"thermal_runtime.json",dict(python=sys.executable,torch=torch.__version__,device=args.device,visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),gpu=torch.cuda.get_device_name(args.device),input_modality="T",batch_size=1))
                print("Strict CogCoM-chat checkpoint loading passed; unchanged RGB Runtime", flush=True)
            print(f"{dataset}/{split}: resuming {n}/{len(records)}", flush=True)
            started = time.perf_counter()
            with pred_path.open("a", encoding="utf-8") as stream:
                for i in range(n, len(records)):
                    record = records[i]
                    path, _ = image_paths[str(record[0])]
                    array, mode = thermal_triplicate(path)
                    height, width = array.shape[:2]
                    Image.fromarray(array,mode='RGB').save(thermal_input,format='PNG')
                    with Image.open(thermal_input) as decoded:
                        if decoded.mode != 'RGB' or not np.array_equal(np.asarray(decoded),array):
                            raise ValueError('Lossless thermal input transport pixel mismatch')
                    torch.cuda.synchronize(args.device)
                    inference_started = time.perf_counter()
                    result = runtime(thermal_input, str(record[3]))
                    torch.cuda.synchronize(args.device)
                    inference_seconds = time.perf_counter()-inference_started
                    gt = gt_box(record)
                    iou = box_iou_float32(result["pred_xyxy"], gt) if result["pred_xyxy"] else 0.0
                    append_row(stream, dict(index=i * args.num_shards + args.shard_id, filename=record[0],
                        caption=str(record[3]), width=width, height=height, gt_xyxy=gt, iou=iou,
                        input_modality="T",thermal_representation="first_channel_repeat3_uint8",
                        thermal_storage_mode=mode,thermal_pixels_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                        inference_seconds=inference_seconds,**result))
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
    finally:
        if "thermal_temp" in locals():
            thermal_temp.cleanup()
        lock.close()


if __name__ == "__main__":
    main()
