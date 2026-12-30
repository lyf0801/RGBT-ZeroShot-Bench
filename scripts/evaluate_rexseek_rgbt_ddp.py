#!/usr/bin/env python3
"""Eight-rank RGB-T evaluation for the official GroundingDINO + RexSeek cascade."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT.parents[1]
sys.path[:0] = [str(ROOT / "vendor/GroundingDINO"), str(ROOT / "vendor/RexSeek"),
               str(ROOT), str(ROOT / "scripts")]

from datasets.rgbt_grounding import split_path
from realvlgr1_thermal_pixels import resolve_image, thermal_image
from rexseek_resume import append_row, atomic_json, read_rows
from rec_offline_alignment_policy import FIRST_SELECTED_POLICY, raw_selected_indices, first_selected_box
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
REXSEEK = ROOT / "checkpoints/rexseek-3b"
GDINO = ROOT / "checkpoints/groundingdino-original-swint"
GDINO_CONFIG = ROOT / "vendor/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
SELECTION = "raw_first_response_index_invalid_first_is_miss_no_union"


def decode_selection(response, candidates):
    """Same raw-first policy used to compute the accepted RGB/T results."""
    raw = raw_selected_indices(response)
    prediction = first_selected_box(raw, candidates)
    return dict(raw_selected_indices=raw,
                selected_index=raw[0] if raw else None,
                selected_indices=[raw[0]] if prediction is not None else [],
                pred_xyxy=prediction, selection=SELECTION)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_rgb(root, filename):
    path = root / "rgbtvg/rgbtvg-images/all/rgb" / filename
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = "../../"
        if target.startswith(prefix):
            moved = HOME / target[len(prefix):]
            if moved.is_file():
                return moved
    raise FileNotFoundError(path)


def xyxy_gt(record):
    x, y, width, height = map(float, record[2])
    return [x, y, x + width, y + height]


def plans(args):
    result, annotations, pairs = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full_count = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                filename, phrase = str(record[0]), str(record[3])
                if not phrase.strip():
                    raise ValueError(f"Empty expression at {annotation}:{index}")
                if filename not in pairs:
                    rgb_path = resolve_rgb(args.data_root, filename)
                    thermal_path = resolve_image(args.data_root, filename)
                    with Image.open(rgb_path) as rgb_image, Image.open(thermal_path) as thermal_image_file:
                        if rgb_image.size != thermal_image_file.size:
                            raise ValueError(f"RGB/T size mismatch: {filename}")
                        size = rgb_image.size
                    pairs[filename] = (str(rgb_path), str(thermal_path), size)
                expected.append(dict(dataset=dataset, split=split, index=index,
                                     filename=filename, caption=phrase,
                                     gt_xyxy=xyxy_gt(record), input_modality="RGB+T"))
            result.append((dataset, split, expected, full_count))
            annotations[f"{dataset}/{split}"] = file_sha(annotation)
    return result, annotations, pairs


def model_source_hashes():
    paths = [Path(__file__), ROOT / "scripts/evaluate_rexseek_official_zenith.py",
             ROOT / "scripts/rec_offline_alignment_policy.py",
             ROOT / "scripts/evaluate_rexseek.py", ROOT / "scripts/rexseek_protocol.py",
             ROOT / "scripts/rexseek_resume.py", ROOT / "scripts/realvlgr1_thermal_pixels.py",
             GDINO_CONFIG, ROOT / "vendor/RexSeek/demos/rexseek_grounding_dino.py",
             ROOT / "vendor/GroundingDINO/groundingdino/util/inference.py",
             ROOT / "vendor/GroundingDINO/groundingdino/util/misc.py",
             ROOT / "vendor/GroundingDINO/groundingdino/datasets/transforms.py",
             ROOT / "vendor/RexSeek/rexseek/utils/inference_utils.py",
             ROOT / "vendor/RexSeek/rexseek/tools/visualize.py",
             ROOT / "checkpoints/rexseek-3b/modeling_rexseek.py",
             ROOT / "checkpoints/rexseek-3b/clip.py",
             ROOT / "checkpoints/rexseek-3b/convnext.py"]
    paths += sorted((ROOT / "vendor/GroundingDINO/groundingdino/models").rglob("*.py"))
    return {str(path.relative_to(ROOT)): file_sha(path) for path in sorted(set(paths)) if path.is_file()}


def runtime_objects(device):
    from groundingdino.models import build_model
    from groundingdino.util.misc import clean_state_dict
    from groundingdino.util.slconfig import SLConfig
    from rexseek.builder import load_rexseek_model
    from rexseek.model.architecture.rexseek import RexSeekQwenConfig
    from rexseek.utils.inference_utils import modify_processor_resolution
    from evaluate_rexseek import verify_loaded_weights
    import evaluate_rexseek_official_zenith as official

    for checkpoint_dir in (REXSEEK, GDINO):
        integrity = json.loads((checkpoint_dir / "integrity_verified.json").read_text())
        for name, expected in integrity["sha256"].items():
            if file_sha(checkpoint_dir / name) != expected:
                raise ValueError(f"Checkpoint SHA256 mismatch: {checkpoint_dir / name}")

    config = SLConfig.fromfile(str(GDINO_CONFIG))
    config.device = "cuda"
    config.text_encoder_type = str(ROOT / "checkpoints/bert-base-uncased")
    detector = build_model(config)
    state = clean_state_dict(torch.load(GDINO / "groundingdino_swint_ogc.pth",
                                       map_location="cpu", weights_only=False)["model"])
    incompat = detector.load_state_dict(state, strict=False)
    if incompat.missing_keys or set(incompat.unexpected_keys) - {"label_enc.weight", "bert.embeddings.position_ids"}:
        raise RuntimeError(f"Unexpected original OGC checkpoint keys: {incompat}")
    detector.eval().to(device)

    rex_config = RexSeekQwenConfig.from_pretrained(str(REXSEEK))
    rex_config.mm_vision_tower = str(ROOT / "checkpoints/clip-vit-large-patch14-336")
    tokenizer, model, processor, _ = load_rexseek_model(
        str(REXSEEK), device_map="auto", device="cuda", config=rex_config,
        delay_load=False)
    verify_loaded_weights(model, REXSEEK)
    model.eval()
    processor, crop = modify_processor_resolution(processor)
    official_functions = official.official_functions()
    return detector, tokenizer, model, processor, crop, official_functions


def image_tensor(image, official_functions):
    return official_functions["gdino_load_image"](image)


def fuse_dino_features(detector, rgb, thermal, device, official_functions):
    from groundingdino.util.misc import nested_tensor_from_tensor_list, NestedTensor

    rgb_tensor = image_tensor(rgb, official_functions).unsqueeze(0).to(device)
    thermal_tensor = image_tensor(thermal, official_functions).unsqueeze(0).to(device)
    if rgb_tensor.shape != thermal_tensor.shape:
        raise ValueError(f"OGC RGB/T transformed shapes differ: {rgb_tensor.shape}, {thermal_tensor.shape}")
    packed_rgb = nested_tensor_from_tensor_list(rgb_tensor)
    packed_t = nested_tensor_from_tensor_list(thermal_tensor)
    with torch.inference_mode():
        feats_rgb, positions_rgb = detector.backbone(packed_rgb)
        feats_t, positions_t = detector.backbone(packed_t)
    if len(feats_rgb) != len(feats_t) or len(positions_rgb) != len(positions_t):
        raise ValueError("OGC RGB/T feature or position level count differs")
    fused, level_shapes = [], []
    for level, (rgb_feat, t_feat, rgb_pos, t_pos) in enumerate(
            zip(feats_rgb, feats_t, positions_rgb, positions_t)):
        rgb_values, rgb_mask = rgb_feat.decompose()
        t_values, t_mask = t_feat.decompose()
        if rgb_values.shape != t_values.shape or not torch.equal(rgb_mask, t_mask):
            raise ValueError(f"OGC RGB/T backbone alignment differs at level {level}")
        if rgb_pos.shape != t_pos.shape or not torch.equal(rgb_pos, t_pos):
            raise ValueError(f"OGC RGB/T positional encodings differ at level {level}")
        fused.append(NestedTensor(rgb_values + t_values, rgb_mask))
        level_shapes.append(list(rgb_values.shape))
    return fused, positions_rgb, dict(raw_sum_exact=True, levels=len(fused),
                                      shapes=level_shapes, position_encoding="single shared copy")


def rexseek_fused_inference(image_rgb, image_thermal, boxes, question, processor,
                            tokenizer, model, crop, official_functions):
    from rexseek.utils.inference_utils import prepare_input_for_rexseek
    template = dict(SYSTEM="<|im_start|>system\n{system}<|im_end|>\n",
                    INSTRUCTION="<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n",
                    SUFFIX="<|im_end|>", SUFFIX_AS_EOS=True, SEP="\n",
                    STOP_WORDS=["<|im_end|>", "<|endoftext|>"])
    thermal_prepared = prepare_input_for_rexseek(image_thermal, processor, tokenizer,
                                                 boxes, question, crop, template)
    state = dict(thermal_low=thermal_prepared["pixel_values"],
                 thermal_aux=thermal_prepared["pixel_values_aux"],
                 image_calls=0, low_calls=0, aux_calls=0, roi_calls=0,
                 levels=0, shapes=[])
    model_encode_images = model.encode_images
    model_encode_objects = model.encode_objects

    def encode_images_fused(self, images, images_aux):
        state["image_calls"] += 1
        low_rgb = self.get_vision_tower()(images)
        low_t = self.get_vision_tower()(state["thermal_low"].to(device=images.device, dtype=images.dtype))
        if low_rgb.shape != low_t.shape:
            raise ValueError(f"RexSeek CLIP RGB/T shapes differ: {low_rgb.shape}, {low_t.shape}")
        low = low_rgb + low_t
        state["low_calls"] += 2

        aux_rgb = self.get_vision_tower_aux()(images_aux)
        aux_t = self.get_vision_tower_aux()(state["thermal_aux"].to(device=images_aux.device, dtype=images_aux.dtype))
        levels_rgb, levels_t = aux_rgb["image_features"], aux_t["image_features"]
        if len(levels_rgb) != 4 or len(levels_t) != 4:
            raise ValueError(f"Expected all four ConvNeXt ROI levels, got {len(levels_rgb)}, {len(levels_t)}")
        fused_levels = []
        for level, (rgb_level, t_level) in enumerate(zip(levels_rgb, levels_t)):
            if rgb_level.shape != t_level.shape:
                raise ValueError(f"RexSeek ConvNeXt RGB/T feature mismatch at level {level}")
            fused_levels.append(rgb_level + t_level)
        state["aux_calls"] += 2
        high_rgb, high_t = aux_rgb["last_feat"], aux_t["last_feat"]
        if high_rgb.shape != high_t.shape:
            raise ValueError("RexSeek final ConvNeXt map shapes differ")
        high = high_rgb + high_t
        state["levels"] = len(fused_levels)
        state["shapes"] = [list(item.shape) for item in fused_levels]
        b, c, h, w = high.shape
        high_tokens = high.view(b, c, h * w).transpose(1, 2)
        if low.shape[:2] != high_tokens.shape[:2]:
            raise ValueError(f"RexSeek CLIP/ConvNeXt token alignment differs: {low.shape}, {high_tokens.shape}")
        image_features = self.mm_projector(torch.cat((low, high_tokens), dim=-1))
        return image_features, fused_levels

    def encode_objects_fused(self, bboxes, visual_outputs_aux, dtype, num_gt_boxes_per_image=None):
        state["roi_calls"] += 1
        return model_encode_objects(bboxes, visual_outputs_aux, dtype, num_gt_boxes_per_image)

    model.encode_images = MethodType(encode_images_fused, model)
    model.encode_objects = MethodType(encode_objects_fused, model)
    try:
        with torch.inference_mode():
            answer = official_functions["inference_rexseek"](
                image_rgb, processor, tokenizer, model, crop, boxes, question)
    finally:
        model.encode_images = model_encode_images
        model.encode_objects = model_encode_objects
    audit = dict(raw_sum_exact=True, image_encode_calls=state["image_calls"],
                 clip_branch_calls=state["low_calls"], convnext_branch_calls=state["aux_calls"],
                 convnext_roi_levels=state["levels"], convnext_feature_shapes=state["shapes"],
                 roi_consumer_calls=state["roi_calls"])
    if state["image_calls"] != 1 or state["low_calls"] != 2 or state["aux_calls"] != 2 or state["roi_calls"] != 1:
        raise RuntimeError(f"Unexpected RexSeek fused consumer call counts: {audit}")
    return answer, audit


def summarize(rows, full_count):
    ious = [float(row["iou"]) for row in rows]
    return dict(n=len(rows), full_split_n=full_count, complete=len(rows) == full_count,
                correct50=sum(value >= .5 for value in ious), correct70=sum(value >= .7 for value in ious),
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


def validate_shard(rows, expected, path, rank, world):
    assigned = [row for row in expected if row["index"] % world == rank]
    if len(rows) > len(assigned):
        raise ValueError(f"Too many cached rows: {path}")
    for position, row in enumerate(rows):
        identity = assigned[position]
        for key in ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality"):
            if row.get(key) != identity[key]:
                raise ValueError(f"Resume identity mismatch: {path}:{position} ({key})")
        if row.get("rank") != rank or row.get("selection") != SELECTION:
            raise ValueError(f"Cached rank/selection differs: {path}:{position}")
        decoded = decode_selection(row.get("response", ""), row.get("candidate_boxes", []))
        for key, value in decoded.items():
            if row.get(key) != value:
                raise ValueError(f"Saved raw-first decode mismatch: {path}:{position} ({key})")
        pred = row.get("pred_xyxy")
        audit = row.get("fusion_audit", {})
        if audit.get("dino_raw_sum") is not True or audit.get("rexseek_raw_sum") is not True:
            raise ValueError(f"Missing two-stage fusion audit: {path}:{position}")
        if row.get("candidate_boxes") and (
                audit.get("rexseek_image_encode_calls") != 1 or
                audit.get("clip_branch_calls") != 2 or
                audit.get("convnext_branch_calls") != 2 or
                audit.get("roi_consumer_calls") != 1 or
                audit.get("convnext_roi_levels") != 4):
            raise ValueError(f"Missing RexSeek actual consumer audit: {path}:{position}")
        actual_iou = box_iou_float32(pred, identity["gt_xyxy"]) if pred is not None else 0.0
        if abs(actual_iou - float(row.get("iou", -1))) > 1e-6:
            raise ValueError(f"IoU mismatch: {path}:{position}")


def merge(output, all_plans, world):
    metrics = {}
    for dataset, split, expected, full_count in all_plans:
        rows, seen = [], set()
        for rank in range(world):
            path = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"
            rank_rows = read_rows(path, repair_tail=False)
            validate_shard(rank_rows, expected, path, rank, world)
            assigned = [item for item in expected if item["index"] % world == rank]
            if len(rank_rows) != len(assigned):
                raise ValueError(f"Incomplete shard {rank}: {dataset}/{split} {len(rank_rows)}/{len(assigned)}")
            for row in rank_rows:
                if row["index"] in seen:
                    raise ValueError(f"Duplicate index: {dataset}/{split}/{row['index']}")
                seen.add(row["index"])
                rows.append(row)
        if len(seen) != len(expected):
            raise ValueError(f"Missing rows: {dataset}/{split}")
        rows.sort(key=lambda row: row["index"])
        destination = output / dataset / f"{split}_predictions.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_rows(destination, rows)
        metrics.setdefault(dataset, {})[split] = summarize(rows, full_count) | {"prediction_file": str(destination)}
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "complete.json", dict(
        complete=all(item["complete"] for splits in metrics.values() for item in splits.values()),
        world_size=world, records=sum(item["n"] for splits in metrics.values() for item in splits.values()),
        sharding=f"sample index % {world} per split"))


def bind_rank_gpu(rank, world):
    current = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible = [item.strip() for item in current.split(",") if item.strip()]
    if not visible:
        available = torch.cuda.device_count()
        visible = [str(index) for index in range(available)]
    if visible:
        if len(visible) < world:
            raise RuntimeError(f"Only {len(visible)} visible devices for world size {world}: {current}")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[rank]
    torch.cuda.set_device(0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Per-rank RexSeek needs one visible GPU, found {torch.cuda.device_count()}")


def main():
    data_root = Path(os.environ.get("ZENITH_HOME", str(HOME))) / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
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
        parser.error("Canonical full requires all rows and eight ranks")
    if any(args.output.resolve().is_relative_to((ROOT / "runs" / name).resolve())
           for name in ("custom_official_rgb", "custom_official_t")):
        parser.error("Single-modal outputs are protected")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", args.expected_world_size))
    if local_world != args.expected_world_size:
        raise RuntimeError("This runner requires one node with all ranks local")
    bind_rank_gpu(local_rank, args.expected_world_size)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    world = dist.get_world_size()
    if world != args.expected_world_size:
        raise RuntimeError(f"Expected {args.expected_world_size} ranks, got {world}")
    device = "cuda:0"

    all_plans, annotations, pairs = plans(args)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    startup = [None]
    if rank == 0:
        try:
            output_lock = (output / ".evaluation.lock").open("a")
            fcntl.flock(output_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            hashes = model_source_hashes()
            rex_integrity = json.loads((REXSEEK / "integrity_verified.json").read_text())
            dino_integrity = json.loads((GDINO / "integrity_verified.json").read_text())
            protocol = dict(model="Original GroundingDINO Swin-T OGC + IDEA-Research/RexSeek-3B",
                            protocol_version=2, detector_checkpoint=dino_integrity,
                            rexseek_checkpoint=rex_integrity, source_sha256=hashes,
                            detector="official IDEA Swin-T OGC; box/text thresholds .25/.25; complete normalized expression as the single detector text; original helper resize 800/max1333",
                            rexseek="official RexSeek GroundingDINO demo prompt, processors, 336 CLIP + 768 ConvNeXt/ROI, FP16 image tensors, BF16 autocast, greedy 512 tokens",
                            rgbt_fusion="same frozen weights independently encode original RGB and repeated-3 thermal; OGC corresponding backbone pyramid tensors raw-summed before its original transformer; RexSeek CLIP patch, all four ConvNeXt ROI maps and final map raw-summed before native projectors; common OGC candidates/coordinates reused by RexSeek",
                            selection=FIRST_SELECTED_POLICY,
                            thermal="original uint8 first channel repeated to RGB; exact image size",
                            sharding=f"sample index % {world} per split", world_size=world,
                            seed=2026, precision="OGC FP32; RexSeek official FP16 weights and BF16 autocast",
                            annotations=annotations, datasets=args.datasets, splits=args.splits,
                            limit=args.limit, data_root=str(args.data_root.resolve()),
                            split_root=str(args.split_root.resolve()),
                            versions={name: importlib.metadata.version(name) for name in
                                      ("torch", "transformers", "numpy", "Pillow", "timm", "open-clip-torch")})
            protocol_path = output / "protocol.json"
            if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
                raise ValueError("Protocol mismatch; refusing to mix RexSeek RGB-T predictions")
            if not protocol_path.exists() and list(output.rglob("*_predictions.jsonl")):
                raise ValueError("Output contains predictions without a matching protocol")
            if not protocol_path.exists():
                atomic_json(protocol_path, protocol)
            startup[0] = dict(ok=True)
            print(f"Preflight passed: {len(all_plans)} splits, {sum(len(p[2]) for p in all_plans)} expressions, {len(pairs)} paired images; {world} ranks", flush=True)
        except Exception as error:
            startup[0] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    dist.broadcast_object_list(startup, src=0)
    if not startup[0]["ok"]:
        raise RuntimeError(startup[0]["error"])

    detector = tokenizer = model = processor = crop = official = None
    rank_dir = output / "shards" / str(rank)
    rank_dir.mkdir(parents=True, exist_ok=True)
    rank_lock = (rank_dir / ".evaluation.lock").open("a")
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    for dataset, split, expected, full_count in all_plans:
        assigned = [item for item in expected if item["index"] % world == rank]
        path = rank_dir / dataset / f"{split}_predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True)
        validate_shard(rows, expected, path, rank, world)
        print(f"[GPU{local_rank}] {dataset}/{split}: resuming {len(rows)}/{len(assigned)} (index % {world} == {rank})", flush=True)
        if len(rows) < len(assigned) and model is None:
            torch.manual_seed(2026)
            random.seed(2026)
            np.random.seed(2026)
            torch.set_num_threads(4)
            detector, tokenizer, model, processor, crop, official = runtime_objects(device)
            atomic_json(rank_dir / "runtime.json", dict(rank=rank, logical_gpu=0,
                        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        rexseek_parameters=sum(p.numel() for p in model.parameters()),
                        detector_dtype=str(next(detector.parameters()).dtype),
                        rexseek_dtype=str(next(model.parameters()).dtype),
                        processor=processor.to_dict()))
        start_time = time.perf_counter()
        c50 = sum(row["iou"] >= .5 for row in rows)
        c70 = sum(row["iou"] >= .7 for row in rows)
        invalid = sum(row["pred_xyxy"] is None for row in rows)
        with path.open("a", encoding="utf8") as stream:
            for position in range(len(rows), len(assigned)):
                item = assigned[position]
                rgb_path = resolve_rgb(args.data_root, item["filename"])
                thermal_path = resolve_image(args.data_root, item["filename"])
                with Image.open(rgb_path) as source:
                    image_rgb = source.convert("RGB")
                image_thermal, thermal_digest = thermal_image(thermal_path)
                phrase = item["caption"].replace("\n", " ").strip()
                dino_features, dino_positions, dino_audit = fuse_dino_features(
                    detector, image_rgb, image_thermal, device, official)
                detector.set_image_features(dino_features, dino_positions)
                with torch.inference_mode():
                    boxes = official["inference_gdino"](image_rgb, [phrase], detector,
                                                         TEXT_TRESHOLD=.25, BOX_TRESHOLD=.25)
                if len(boxes) > 100:
                    raise RuntimeError("OGC returned more than RexSeek's 100 object-token slots")
                answer, rex_audit = "", dict(raw_sum_exact=True, image_encode_calls=0,
                                               clip_branch_calls=0, convnext_branch_calls=0,
                                               convnext_roi_levels=0, convnext_feature_shapes=[],
                                               roi_consumer_calls=0)
                if len(boxes):
                    question = f"Please detect {phrase} in this image. Answer the question with object indexes."
                    answer, rex_audit = rexseek_fused_inference(
                        image_rgb, image_thermal, boxes, question, processor, tokenizer,
                        model, crop, official)
                candidate_boxes = boxes.detach().float().cpu().tolist()
                decoded = decode_selection(answer, candidate_boxes)
                prediction = decoded["pred_xyxy"]
                iou = box_iou_float32(prediction, item["gt_xyxy"]) if prediction is not None else 0.0
                fusion_audit = dict(dino_raw_sum=dino_audit["raw_sum_exact"],
                                    dino_levels=dino_audit["levels"],
                                    dino_shapes=dino_audit["shapes"],
                                    dino_position_encoding=dino_audit["position_encoding"],
                                    rexseek_raw_sum=rex_audit["raw_sum_exact"],
                                    rexseek_image_encode_calls=rex_audit["image_encode_calls"],
                                    clip_branch_calls=rex_audit["clip_branch_calls"],
                                    convnext_branch_calls=rex_audit["convnext_branch_calls"],
                                    convnext_roi_levels=rex_audit["convnext_roi_levels"],
                                    convnext_feature_shapes=rex_audit["convnext_feature_shapes"],
                                    roi_consumer_calls=rex_audit["roi_consumer_calls"])
                row = dict(item, detector_prompt=phrase, question=question if len(boxes) else None,
                           width=image_rgb.width, height=image_rgb.height,
                           candidate_boxes=candidate_boxes, **decoded,
                           iou=iou, response=answer,
                           no_candidate=len(boxes) == 0, rank=rank,
                           fusion="raw_elementwise_dino_backbone_and_rexseek_clip_convnext_roi",
                           fusion_audit=fusion_audit,
                           thermal_pixels_sha256=thermal_digest)
                append_row(stream, row)
                c50 += int(iou >= .5)
                c70 += int(iou >= .7)
                invalid += int(prediction is None)
                count = position + 1
                if count % 20 == 0 or count == len(assigned):
                    print(f"[GPU{local_rank}] {dataset}/{split} shard={rank} {count}/{len(assigned)} index={item['index']} Acc50={100*c50/count:.2f} Acc70={100*c70/count:.2f} invalid={invalid} elapsed={time.perf_counter()-start_time:.1f}s", flush=True)
    dist.barrier()
    if rank == 0:
        merge(output, all_plans, world)
        print(f"Completed GroundingDINO + RexSeek RGB-T: {output}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
