#!/usr/bin/env python3
"""Distributed RGB-T evaluation for official MM-Grounding-DINO Swin-L."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'adapters/mmgdino'
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/mmgdino-runtime"), str(SOURCE), str(ROOT / "scripts")]

from datasets.rgbt_grounding import split_path
from mmgdino_thermal_pixels import thermal_png
from realvlgr1_thermal_pixels import resolve_image
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
CONFIG = SOURCE / "configs/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg.py"
CHECKPOINT = ROOT / "checkpoints/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth"
CHECKPOINT_SHA256 = "34dcdc535a0eb020deda881fe8b4c49b324defe764d85f94d8282fb287cd0208"
OFFICIAL_URL = "https://download.openmmlab.com/mmdetection/v3.0/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_path(root, filename, modality):
    if modality == "T":
        return resolve_image(root, filename)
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


def gt_xyxy(record):
    x, y, width, height = (float(value) for value in record[2])
    return [x, y, x + width, y + height]


def plans(args):
    all_plans, annotations, pairs = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full_size = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                filename, phrase = str(record[0]), str(record[3])
                if not phrase.strip():
                    raise ValueError(f"Empty expression at {annotation}:{index}")
                if filename not in pairs:
                    rgb = image_path(args.data_root, filename, "RGB")
                    thermal = image_path(args.data_root, filename, "T")
                    with Image.open(rgb) as image_rgb, Image.open(thermal) as image_t:
                        if image_rgb.size != image_t.size:
                            raise ValueError(f"RGB/T dimensions differ: {filename}")
                        width, height = image_rgb.size
                    pairs[filename] = (str(rgb), str(thermal), width, height)
                expected.append(dict(dataset=dataset, split=split, index=index,
                                     filename=filename, caption=phrase,
                                     gt_xyxy=gt_xyxy(record), input_modality="RGB+T"))
            all_plans.append((dataset, split, expected, full_size))
            annotations[f"{dataset}/{split}"] = sha(annotation)
    return all_plans, annotations, pairs


def load_model(device):
    from mmcv.transforms import Compose
    from mmengine.config import Config
    from mmdet.apis import init_detector
    from mmdet.utils import get_test_pipeline_cfg

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    digest = sha(CHECKPOINT)
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Checkpoint SHA256 mismatch: {digest}")
    cfg = Config.fromfile(str(CONFIG))
    cfg.model.language_model.name = str(ROOT / "checkpoints/bert-base-uncased")
    cfg.model.backbone.init_cfg = None
    model = init_detector(cfg, str(CHECKPOINT), device=device)
    model.eval()
    pipeline_cfg = [item for item in get_test_pipeline_cfg(cfg)
                    if item.get("type") != "LoadAnnotations"]
    return model, Compose(pipeline_cfg)


def model_input(model, pipeline, path, phrase):
    phrase = str(phrase).replace("\n", " ").strip()
    sample = pipeline(dict(img_path=str(path), img_id=0, text=phrase,
                           custom_entities=False, tokens_positive=-1))
    return model.data_preprocessor({
        "inputs": [sample["inputs"]],
        "data_samples": [sample["data_samples"]],
    }, training=False)


def fused_predict(model, pipeline, rgb_path, thermal_path, phrase):
    rgb = model_input(model, pipeline, rgb_path, phrase)
    thermal = model_input(model, pipeline, thermal_path, phrase)
    if rgb["inputs"].shape != thermal["inputs"].shape:
        raise ValueError(f"Preprocessed RGB/T shapes differ: {rgb['inputs'].shape}, {thermal['inputs'].shape}")
    rgb_meta = rgb["data_samples"][0].metainfo
    thermal_meta = thermal["data_samples"][0].metainfo
    for key in ("img_shape", "pad_shape", "scale_factor"):
        if rgb_meta.get(key) != thermal_meta.get(key):
            raise ValueError(f"RGB/T transform metadata differs at {key}: {rgb_meta.get(key)} vs {thermal_meta.get(key)}")

    original_extract_feat = model.extract_feat
    consumed = [0]
    try:
        with torch.inference_mode():
            rgb_feats = original_extract_feat(rgb["inputs"])
            thermal_feats = original_extract_feat(thermal["inputs"])
            if len(rgb_feats) != len(thermal_feats):
                raise ValueError("RGB/T FPN level count differs")
            fused = []
            for level, (feat_rgb, feat_t) in enumerate(zip(rgb_feats, thermal_feats)):
                if feat_rgb.shape != feat_t.shape:
                    raise ValueError(f"RGB/T FPN shape differs at level {level}: {feat_rgb.shape} vs {feat_t.shape}")
                if feat_rgb.dtype != feat_t.dtype or feat_rgb.device != feat_t.device:
                    raise ValueError(f"RGB/T FPN dtype/device differs at level {level}")
                fused.append(feat_rgb + feat_t)

            def use_fused_features(_batch_inputs):
                consumed[0] += 1
                return tuple(fused)

            model.extract_feat = use_fused_features
            # Continue through the official text encoder, grounding transformer,
            # proposal decoder and post-processing with the RGB sample metadata.
            result = model.predict(rgb["inputs"], rgb["data_samples"])[0]
    finally:
        model.extract_feat = original_extract_feat
    if consumed[0] != 1:
        raise RuntimeError(f"Expected official predict() to consume fused FPN features once, got {consumed[0]}")
    audit = dict(raw_sum_exact=True, downstream_extract_feat_calls=consumed[0],
                 fpn_levels=len(fused),
                 fpn_shapes=[list(feature.shape) for feature in fused],
                 fpn_dtypes=[str(feature.dtype) for feature in fused])
    return result, audit


def summarize(rows, full_size):
    ious = [float(row["iou"]) for row in rows]
    return dict(n=len(rows), full_split_n=full_size, complete=len(rows) == full_size,
                correct50=sum(value >= .5 for value in ious),
                correct70=sum(value >= .7 for value in ious),
                invalid=sum(row.get("pred_xyxy") is None for row in rows),
                acc50=sum(value >= .5 for value in ious) / max(len(ious), 1),
                acc70=sum(value >= .7 for value in ious) / max(len(ious), 1),
                mean_iou=sum(ious) / max(len(ious), 1))


def write_rows(path, rows):
    temporary = path.with_name(path.name + ".merge.tmp")
    with temporary.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_rows(rows, expected, path, rank, world):
    assigned = [item for item in expected if item["index"] % world == rank]
    if len(rows) > len(assigned):
        raise ValueError(f"Too many cached rows: {path}")
    for offset, row in enumerate(rows):
        identity = assigned[offset]
        for key in ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality"):
            if row.get(key) != identity[key]:
                raise ValueError(f"Resume identity mismatch at {path}:{offset} ({key})")
        if row.get("rank") != rank or row.get("fusion") != "raw_elementwise_swin_fpn_rgb_plus_thermal":
            raise ValueError(f"Cached rank/fusion mismatch: {path}:{offset}")
        audit = row.get("fusion_audit", {})
        if audit.get("raw_sum_exact") is not True or audit.get("downstream_extract_feat_calls") != 1 or audit.get("fpn_levels") != 5:
            raise ValueError(f"Missing fused-feature consumer audit: {path}:{offset}")
        pred = row.get("pred_xyxy")
        if pred is not None and (len(pred) != 4 or not all(math.isfinite(float(x)) for x in pred)
                                 or pred[2] <= pred[0] or pred[3] <= pred[1]):
            raise ValueError(f"Malformed box in {path}:{offset}")
        actual_iou = box_iou_float32(pred, identity["gt_xyxy"]) if pred is not None else 0.0
        if abs(actual_iou - float(row.get("iou", -1))) > 1e-6:
            raise ValueError(f"Cached IoU mismatch: {path}:{offset}")


def merge(output, all_plans, world):
    metrics = {}
    for dataset, split, expected, full_size in all_plans:
        merged, seen = [], set()
        for rank in range(world):
            path = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"
            rows = read_rows(path, repair_tail=False)
            validate_rows(rows, expected, path, rank, world)
            assigned = [item for item in expected if item["index"] % world == rank]
            if len(rows) != len(assigned):
                raise ValueError(f"Incomplete shard {rank}: {dataset}/{split} {len(rows)}/{len(assigned)}")
            for row in rows:
                if row["index"] in seen:
                    raise ValueError(f"Duplicate index: {dataset}/{split}/{row['index']}")
                seen.add(row["index"])
                merged.append(row)
        if len(seen) != len(expected):
            raise ValueError(f"Missing indices in {dataset}/{split}")
        merged.sort(key=lambda row: row["index"])
        destination = output / dataset / f"{split}_predictions.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_rows(destination, merged)
        metrics.setdefault(dataset, {})[split] = summarize(merged, full_size) | {"prediction_file": str(destination)}
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "complete.json", dict(
        complete=all(item["complete"] for splits in metrics.values() for item in splits.values()),
        world_size=world, records=sum(item["n"] for splits in metrics.values() for item in splits.values()),
        sharding=f"sample index % {world} per split"))


def main():
    data_root = Path(os.environ.get("ZENITH_HOME", "../..")) / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=data_root / "image_data")
    parser.add_argument("--split-root", type=Path, default=data_root / "ref_data_shuffled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-world-size", type=int, default=8)
    args = parser.parse_args()
    if args.expected_world_size not in (2, 8):
        parser.error("--expected-world-size must be 2 or 8")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.output.name == "full" and (args.limit is not None or args.expected_world_size != 8):
        parser.error("Canonical full requires all records and eight ranks")
    if any(args.output.resolve().is_relative_to((ROOT / "runs" / name).resolve())
           for name in ("custom_official_rgb", "custom_official_t")):
        parser.error("RGB and T result directories are protected")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", args.expected_world_size))
    if local_world != args.expected_world_size:
        raise ValueError("This runner expects one node with all ranks local")
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    world = dist.get_world_size()
    if world != args.expected_world_size:
        raise ValueError(f"Expected {args.expected_world_size} ranks, got {world}")

    output = args.output.resolve()
    all_plans, annotations, pairs = plans(args)
    output.mkdir(parents=True, exist_ok=True)
    startup = [None]
    if rank == 0:
        try:
            lock = (output / ".evaluation.lock").open("a")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if sha(CHECKPOINT) != CHECKPOINT_SHA256:
                raise ValueError("Swin-L checkpoint SHA256 mismatch")
            files = [Path(__file__), CONFIG, ROOT / "scripts/mmgdino_thermal_pixels.py",
                     ROOT / "scripts/evaluate_mmgdino.py", ROOT / "scripts/rexseek_resume.py",
                     ROOT / "scripts/verify_mllm_zero_shot.py"]
            import mmdet
            mmdet_root = Path(mmdet.__file__).parent
            files += sorted((mmdet_root / "models").rglob("*.py"))
            files += sorted((mmdet_root / "datasets/transforms").glob("*.py"))
            files += sorted((mmdet_root / "utils").glob("*.py"))
            files = sorted(set(files))
            protocol = dict(model="OpenMMLab MM-Grounding-DINO Swin-L",
                            config=str(CONFIG.resolve()), checkpoint=str(CHECKPOINT.resolve()),
                            official_checkpoint_url=OFFICIAL_URL, checkpoint_sha256=CHECKPOINT_SHA256,
                            source_sha256={(str(path.relative_to(ROOT)) if ROOT in path.parents else "mmdet/" + str(path.relative_to(mmdet_root))): sha(path) for path in files},
                            input="original RGB and original uint8 thermal first channel repeated to RGB; each uses the unchanged official MMDetection test pipeline (keep-ratio short edge 800, long edge <=1333)",
                            fusion="same frozen Swin-L+FPN separately encodes RGB and T; raw elementwise sum at each of five FPN levels before official text-conditioned grounding transformer; no learned module/normalization/dimension change",
                            rec="MM-GDINO official REC route; whole expression text, custom_entities=False, tokens_positive=-1; highest-score predicted box only",
                            postprocess="original MMDetection bbox head and rescale postprocess; GT used only for metrics",
                            precision="official predict path, checkpoint FP32; no autocast wrapper is applied during inference",
                            sharding=f"sample index % {world} per split", world_size=world,
                            annotations=annotations, datasets=args.datasets, splits=args.splits,
                            limit=args.limit, data_root=str(args.data_root.resolve()),
                            split_root=str(args.split_root.resolve()),
                            versions={name: importlib.metadata.version(name) for name in ("torch", "mmcv", "mmengine", "mmdet")})
            protocol_path = output / "protocol.json"
            if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
                raise ValueError("Protocol mismatch; refusing to mix MM-GroundingDINO RGB-T results")
            if not protocol_path.exists() and list(output.rglob("*_predictions.jsonl")):
                raise ValueError("Existing prediction data without matching RGB-T protocol")
            if not protocol_path.exists():
                atomic_json(protocol_path, protocol)
            startup[0] = dict(ok=True)
            print(f"Preflight passed: {len(all_plans)} splits, {sum(len(item[2]) for item in all_plans)} expressions, {len(pairs)} paired images, checkpoint verified, {world} ranks", flush=True)
        except Exception as error:
            startup[0] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    dist.broadcast_object_list(startup, src=0)
    if not startup[0]["ok"]:
        raise RuntimeError(startup[0]["error"])

    rank_dir = output / "shards" / str(rank)
    rank_dir.mkdir(parents=True, exist_ok=True)
    rank_lock = (rank_dir / ".evaluation.lock").open("a")
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    model = pipeline = None
    for dataset, split, expected, full_size in all_plans:
        assigned = [item for item in expected if item["index"] % world == rank]
        path = rank_dir / dataset / f"{split}_predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True)
        validate_rows(rows, expected, path, rank, world)
        print(f"[GPU{local_rank}] {dataset}/{split}: resuming {len(rows)}/{len(assigned)} (index % {world} == {rank})", flush=True)
        if len(rows) < len(assigned) and model is None:
            model, pipeline = load_model(f"cuda:{local_rank}")
        rgb_root = args.data_root
        start_time = __import__("time").perf_counter()
        c50 = sum(row["iou"] >= .5 for row in rows)
        c70 = sum(row["iou"] >= .7 for row in rows)
        invalid = sum(row["pred_xyxy"] is None for row in rows)
        with path.open("a", encoding="utf8") as stream:
            for pos in range(len(rows), len(assigned)):
                item = assigned[pos]
                rgb = image_path(rgb_root, item["filename"], "RGB")
                thermal, thermal_digest = thermal_png(image_path(rgb_root, item["filename"], "T"))
                result, fusion_audit = fused_predict(model, pipeline, rgb, thermal, item["caption"])
                instances = result.pred_instances
                pred, score = None, None
                if len(instances) > 0:
                    choice = int(instances.scores.argmax().item())
                    pred = [float(value) for value in instances.bboxes[choice].detach().float().cpu().tolist()]
                    score = float(instances.scores[choice].detach().float().cpu().item())
                    meta = result.metainfo
                    width, height = meta["ori_shape"][1], meta["ori_shape"][0]
                    pred = [min(max(pred[0], 0), width), min(max(pred[1], 0), height),
                            min(max(pred[2], 0), width), min(max(pred[3], 0), height)]
                    if pred[2] <= pred[0] or pred[3] <= pred[1]:
                        pred = None
                iou = box_iou_float32(pred, item["gt_xyxy"]) if pred is not None else 0.0
                row = dict(item, pred_xyxy=pred, score=score, iou=iou, rank=rank,
                           fusion="raw_elementwise_swin_fpn_rgb_plus_thermal",
                           fusion_audit=fusion_audit,
                           thermal_pixels_sha256=thermal_digest)
                append_row(stream, row)
                c50 += int(iou >= .5)
                c70 += int(iou >= .7)
                invalid += int(pred is None)
                count = pos + 1
                if count % 20 == 0 or count == len(assigned):
                    print(f"[GPU{local_rank}] {dataset}/{split} shard={rank} {count}/{len(assigned)} index={item['index']} Acc50={100*c50/count:.2f} Acc70={100*c70/count:.2f} invalid={invalid} elapsed={__import__('time').perf_counter()-start_time:.1f}s", flush=True)
    dist.barrier()
    if rank == 0:
        merge(output, all_plans, world)
        print(f"Completed MM-GroundingDINO Swin-L RGB-T: {output}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
