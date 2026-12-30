#!/usr/bin/env python3
"""Official LION-FlanT5-XXL thermal-only referring-expression evaluation."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import torch
from datasets.rgbt_grounding import split_path
from lion_thermal_runtime_zenith import resolve_image, parse_normalized_box, LionRuntime, SOURCE_COMMIT, WEIGHT_REVISION, T5_REVISION
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA=ROOT.parents[1]/"RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-weights", type=Path, default=ROOT / "checkpoints/lion-flant5-xxl/LION-FlanT5-XXL.pth")
    parser.add_argument("--data-root", type=Path, default=DATA / "image_data")
    parser.add_argument("--split-root", type=Path, default=DATA / "ref_data_shuffled")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    actual_commit = subprocess.check_output(
        ["git", "-C", str(ROOT / "vendor/JiuTian-LION"), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_commit != SOURCE_COMMIT:
        raise ValueError(f"Unexpected official JiuTian-LION commit: {actual_commit}")

    plans, annotations = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full_count = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                image = resolve_image(args.data_root,record[0])
                if not image.is_file():
                    raise FileNotFoundError(image)
                if not str(record[3]).strip():
                    raise ValueError(f"Empty expression in {annotation}")
            annotations[f"{dataset}/{split}"] = sha256(annotation)
            plans.append((dataset, split, records, full_count))
    print(f"Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records", flush=True)
    if args.check_only:
        return

    required = [
        args.model_weights,
        ROOT / "checkpoints/flan-t5-xxl/config.json",
        ROOT / "checkpoints/flan-t5-xxl/model.safetensors.index.json",
        ROOT / "checkpoints/groundinggpt-aux/eva_vit_g.pth",
        ROOT / "checkpoints/ram_swin_large_14m.pth",
        ROOT / "checkpoints/bert-base-uncased/config.json",
        ROOT / "checkpoints/lion-flant5-xxl/integrity_verified.json",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"{path}; run scripts/setup_lion.sh")
    verified = json.loads((ROOT / "checkpoints/lion-flant5-xxl/integrity_verified.json").read_text())
    if verified.get("revision") != WEIGHT_REVISION:
        raise ValueError("Unexpected LION checkpoint revision")
    if sha256(args.model_weights) != verified["sha256"]["LION-FlanT5-XXL.pth"]:
        raise ValueError("LION checkpoint differs from the verified official weight")
    t5_verified = json.loads((ROOT / "checkpoints/flan-t5-xxl/integrity_verified.json").read_text())
    if t5_verified.get("revision") != T5_REVISION or len(t5_verified.get("sha256", {})) < 5:
        raise ValueError("FlanT5-XXL download/integrity verification is incomplete")

    for name,h in t5_verified["sha256"].items():
        if sha256(ROOT/"checkpoints/flan-t5-xxl"/name)!=h:raise ValueError("T5 SHA mismatch: "+name)
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT/"runs/custom_official_rgb").resolve()):parser.error("RGB output protected")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output exists: {args.output}; use --resume")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    config = ROOT / "configs/lion_flant5xxl.yaml"
    manifest = dict(
        model="JiuTian-LION FlanT5-XXL",evaluator_sha256=sha256(Path(__file__)),thermal_runtime_sha256=sha256(ROOT/"scripts/lion_thermal_runtime_zenith.py"),config_sha256=sha256(config),
        official_source_commit=SOURCE_COMMIT,
        official_weight_revision=WEIGHT_REVISION,
        official_weight_sha256=json.loads((ROOT / "checkpoints/lion-flant5-xxl/integrity_verified.json").read_text())["sha256"]["LION-FlanT5-XXL.pth"],
        flan_t5="google/flan-t5-xxl",
        flan_t5_revision=T5_REVISION,
        auxiliary_models={
            "EVA-ViT-G": sha256(ROOT / "checkpoints/groundinggpt-aux/eva_vit_g.pth"),
            "RAM-Swin-Large": sha256(ROOT / "checkpoints/ram_swin_large_14m.pth"),
            "BERT-base-uncased": sha256(ROOT / "checkpoints/bert-base-uncased/pytorch_model.bin"),
        },
        input_modality="T only; uint8 channel repeated3; tags generated from thermal by official RAM",
        input_size="official 224x224 stretch resize; CLIP normalization",
        precision="FlanT5 BF16; EVA ViT FP16; RAM FP32, as implemented by official code",
        prompt="official region-level REC: In the image <image>, can you locate {expression} and let me know its coordinates?",
        ram_tag_threshold=0.85,
        eval_mode="all components including lazily initialized RAM are eval/frozen",
        generation={"category": "region_level", "num_beams": 5, "max_new_tokens": 256, "repetition_penalty": 1.5},
        box_policy="parse first four-number normalized [x1,y1,x2,y2] generated by LION; map to original RGB image; no GT selection",
        invalid_policy="count as miss; no retry",
        annotations=annotations,
        limit=args.limit,
        iou="float32 continuous xyxy; >=0.5 and >=0.7",
    )
    protocol = args.output / "protocol.json"
    if protocol.exists():
        previous = json.loads(protocol.read_text())
        for key, value in manifest.items():
            if previous.get(key) != value:
                raise ValueError(f"Protocol mismatch: {key}")
    else:
        atomic_json(protocol, manifest)

    metrics_path = args.output / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    runtime = None
    for dataset, split, records, full_count in plans:
        prediction_path = args.output / dataset / f"{split}_predictions.jsonl"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(prediction_path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f"Too many cached rows: {prediction_path}")
        count = correct50 = correct70 = invalid = 0
        iou_sum = 0.0
        for index, row in enumerate(rows):
            record = records[index]
            if row.get("modality")!="T":raise ValueError("Non-thermal cache")
            if parse_normalized_box(row["response"],row["width"],row["height"])!=row["pred_xyxy"]:raise ValueError("Cached parse mismatch")
            target = gt_box(record)
            if (row["index"], row["filename"], row["caption"], row["gt_xyxy"]) != (index, record[0], str(record[3]), target):
                raise ValueError(f"Resume sample mismatch: {prediction_path}:{index}")
            iou = box_iou_float32(row["pred_xyxy"], target) if row["pred_xyxy"] else 0.0
            if abs(iou - row["iou"]) > 1e-5:
                raise ValueError(f"Resume IoU mismatch: {prediction_path}:{index}")
            count += 1
            correct50 += iou >= 0.5
            correct70 += iou >= 0.7
            invalid += row["pred_xyxy"] is None
            iou_sum += iou
        if count < len(records) and runtime is None:
            runtime = LionRuntime(args.device, config, args.model_weights)
            atomic_json(args.output/"loading_info.json",runtime.model.checkpoint_load_audit)
        started = time.perf_counter()
        print(f"{dataset}/{split}: resuming {count}/{len(records)}", flush=True)
        with prediction_path.open("a", encoding="utf-8") as stream:
            for index in range(count, len(records)):
                record = records[index]
                image = resolve_image(args.data_root,record[0])
                result = runtime(image, str(record[3]))
                target = gt_box(record)
                iou = box_iou_float32(result["pred_xyxy"], target) if result["pred_xyxy"] else 0.0
                append_row(stream, dict(
                    index=index, filename=record[0], caption=str(record[3]),modality="T",thermal_pixels_sha256=result["thermal_pixels_sha256"],
                    width=result["width"], height=result["height"], response=result["response"],
                    tags=result["tags"], pred_xyxy=result["pred_xyxy"], gt_xyxy=target, iou=iou,
                ))
                count += 1
                correct50 += iou >= 0.5
                correct70 += iou >= 0.7
                invalid += result["pred_xyxy"] is None
                iou_sum += iou
                if count % 20 == 0 or count == len(records):
                    print(f"{dataset}/{split} {count}/{len(records)} Acc50={100*correct50/count:.2f} Acc70={100*correct70/count:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        metrics.setdefault(dataset, {})[split] = dict(
            n=count, full_split_n=full_count, complete=count == full_count,
            correct50=correct50, correct70=correct70, invalid=invalid,
            acc50=correct50/max(count, 1), acc70=correct70/max(count, 1),
            mean_iou=iou_sum/max(count, 1), prediction_file=str(prediction_path),
            annotation_sha256=annotations[f"{dataset}/{split}"],
        )
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
