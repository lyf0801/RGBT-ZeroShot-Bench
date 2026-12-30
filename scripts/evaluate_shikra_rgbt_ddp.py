#!/usr/bin/env python3
"""Shikra RGB-T zero-shot REC with frozen visual feature addition and DDP sharding."""
import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/Shikra"), str(ROOT), str(ROOT / "scripts")]
from datasets.rgbt_grounding import split_path
from realvlgr1_thermal_pixels import resolve_image, thermal_image
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
SOURCE_COMMIT = "ff79a4ced85d21739e1a4c5cec9e1e8f896b962c"
DELTA_REVISION = "3f9519647a3ce92099a201741a9a63e0e9b9b4cf"
PROMPT = "Can you point out {expression} in the image <image> and provide the coordinates of its location?"


def input_phrase(expression):
    # Exactly the accepted RGB and Thermal callers; keep raw caption for identity.
    return ' '.join(str(expression).split())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_integrity(asset):
    manifest = json.loads((asset / "integrity_verified.json").read_text())
    for name, expected in manifest["sha256"].items():
        actual = sha(asset / name)
        if actual != expected:
            raise ValueError(f"Checkpoint SHA256 mismatch: {asset / name}")
    return manifest


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def decode_box(answer, width, height, formatter):
    groups = formatter.extract(answer)
    if len(groups) != 1 or len(groups[0]) != 1:
        return None, "missing_or_multiple_boxes"
    coords = groups[0][0]
    if len(coords) != 4 or not all(math.isfinite(x) for x in coords):
        return None, "malformed_box"
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None, "out_of_range_or_degenerate_box"
    side = max(width, height)
    box = [x1 * side, y1 * side, x2 * side, y2 * side]
    if width > height:
        offset = (width - height) // 2
        box[1] -= offset; box[3] -= offset
    elif height > width:
        offset = (height - width) // 2
        box[0] -= offset; box[2] -= offset
    box = [max(0., min(float(width), box[0])), max(0., min(float(height), box[1])),
           max(0., min(float(width), box[2])), max(0., min(float(height), box[3]))]
    if box[0] >= box[2] or box[1] >= box[3]:
        return None, "box_outside_original_image"
    return box, None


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


def make_plans(args):
    plans, annotations, pairs = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location="cpu", weights_only=False)
            full = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                filename, expression = str(record[0]), str(record[3])
                if not expression.strip():
                    raise ValueError(f"Empty expression: {annotation}:{index}")
                if filename not in pairs:
                    rgb = rgb_path(args.data_root, filename)
                    thermal = resolve_image(args.data_root, filename)
                    with Image.open(rgb) as image_rgb, Image.open(thermal) as image_t:
                        if image_rgb.size != image_t.size:
                            raise ValueError(f"RGB/T image geometry differs: {filename}")
                    pairs[filename] = (str(rgb), str(thermal))
                expected.append(dict(dataset=dataset, split=split, index=index,
                    filename=filename, caption=expression, gt_xyxy=gt_box(record), input_modality="RGB+T"))
            annotations[f"{dataset}/{split}"] = sha(annotation)
            plans.append((dataset, split, expected, full))
    return plans, annotations, pairs


def summary(rows, full):
    ious = [float(row["iou"]) for row in rows]
    return dict(n=len(rows), full_split_n=full, complete=len(rows) == full,
        correct50=sum(iou >= .5 for iou in ious), correct70=sum(iou >= .7 for iou in ious),
        invalid=sum(row.get("pred_xyxy") is None for row in rows),
        acc50=sum(iou >= .5 for iou in ious) / max(len(rows), 1),
        acc70=sum(iou >= .7 for iou in ious) / max(len(rows), 1),
        mean_iou=sum(ious) / max(len(rows), 1))


def write_jsonl(path, rows):
    tmp = path.with_name(path.name + ".merge.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def check_rows(rows, expected, path, rank, world):
    assigned = [row for row in expected if row["index"] % world == rank]
    if len(rows) > len(assigned):
        raise ValueError(f"Too many cached shard rows: {path}")
    for pos, row in enumerate(rows):
        identity = assigned[pos]
        if any(row.get(key) != identity[key] for key in ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality")):
            raise ValueError(f"Resume identity mismatch: {path}:{pos}")
        audit = row.get("fusion_audit", {})
        if audit.get("vision_calls") != 2 or audit.get("raw_preprojector_sum_exact") is not True or audit.get("projector_received_sum_exact") is not True:
            raise ValueError(f"Missing/failed fusion-point audit: {path}:{pos}")
        if row.get("prompt") != PROMPT.format(expression=input_phrase(identity["caption"])) or row.get("fusion") != "F_RGB + F_T before native mm_projector":
            raise ValueError(f"Prompt/fusion differs from protocol: {path}:{pos}")
        pred = row.get("pred_xyxy")
        if pred is not None and (len(pred) != 4 or not all(math.isfinite(x) for x in pred) or pred[2] <= pred[0] or pred[3] <= pred[1]):
            raise ValueError(f"Invalid box: {path}:{pos}")
        score = float(box_iou_float32(pred, identity["gt_xyxy"])) if pred is not None else 0.
        if abs(float(row.get("iou", -1)) - score) > 1e-6:
            raise ValueError(f"Cached IoU mismatch: {path}:{pos}")


def merge(output, plans, world):
    metrics = {}
    for dataset, split, expected, full in plans:
        merged, seen = [], set()
        for rank in range(world):
            shard = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"
            rows = read_rows(shard, repair_tail=False)
            check_rows(rows, expected, shard, rank, world)
            assigned = [row for row in expected if row["index"] % world == rank]
            if len(rows) != len(assigned):
                raise ValueError(f"Incomplete shard {rank}: {dataset}/{split} {len(rows)}/{len(assigned)}")
            for row in rows:
                if row["index"] in seen:
                    raise ValueError(f"Duplicate sample index: {dataset}/{split}/{row['index']}")
                seen.add(row["index"]); merged.append(row)
        if len(seen) != len(expected):
            raise ValueError(f"Missing sample indices: {dataset}/{split}")
        merged.sort(key=lambda row: row["index"])
        destination = output / dataset / f"{split}_predictions.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True); write_jsonl(destination, merged)
        metrics.setdefault(dataset, {})[split] = summary(merged, full) | {"prediction_file": str(destination)}
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "complete.json", dict(
        complete=all(row["complete"] for splits in metrics.values() for row in splits.values()),
        world_size=world, sharding=f"sample index % {world} within each split"))


class Runtime:
    def __init__(self, model_path, clip_path, device):
        from mmengine import Config
        from mllm.dataset.process_function import PlainBoxFormatter
        from mllm.models.builder.build_shikra import load_pretrained_shikra
        self.model_args = Config(dict(
            type="shikra", version="v1", cache_dir=None,
            model_name_or_path=str(model_path), vision_tower=str(clip_path),
            pretrain_mm_mlp_adapter=None, mm_vision_select_layer=-2,
            model_max_length=2048, freeze_backbone=False, tune_mm_mlp_adapter=False,
            freeze_mm_mlp_adapter=False, is_multimodal=True, sep_image_conv_front=False,
            image_token_len=256, mm_use_im_start_end=True,
            target_processor=dict(boxes=dict(type="PlainBoxFormatter")),
            process_func_args=dict(conv=dict(type="ShikraConvProcess"), target=dict(type="BoxFormatProcess"),
                text=dict(type="ShikraTextProcess"), image=dict(type="ShikraImageProcessor")),
            conv_args=dict(conv_template="vicuna_v1.1", transforms=dict(type="Expand2square"),
                tokenize_kwargs=dict(truncation_size=None)),
            gen_kwargs_set_pad_token_id=True, gen_kwargs_set_bos_token_id=True,
            gen_kwargs_set_eos_token_id=True))
        training_args = Config(dict(bf16=False, fp16=True, device=device, fsdp=None))
        self.model, self.preprocessor = load_pretrained_shikra(
            self.model_args, training_args, torch_dtype=torch.float16, low_cpu_mem_usage=True)
        self.model.to(dtype=torch.float16, device=device).eval()
        self.tower = self.model.model.vision_tower[0]
        self.tower.to(dtype=torch.float16, device=device)
        self.formatter = PlainBoxFormatter()
        self.preprocessor["target"] = {"boxes": self.formatter}
        self.device = device
        self.vision_calls = self.fusion_calls = self.projector_checks = 0
        self.last_audit = {}

    def infer(self, rgb_path, thermal_path, phrase):
        from mllm.dataset.builder import prepare_interactive
        from mllm.dataset.utils.transform import expand2square

        with Image.open(rgb_path) as source:
            rgb = source.convert("RGB")
        thermal, thermal_sha = thermal_image(thermal_path)
        width, height = rgb.size
        rgb_square, thermal_square = expand2square(rgb), expand2square(thermal)
        if rgb_square.size != thermal_square.size:
            raise ValueError("Shikra Expand2square produced different RGB/T canvas sizes")
        prompt = PROMPT.format(expression=input_phrase(phrase))

        def make_inputs(image):
            ds = prepare_interactive(self.model_args, self.preprocessor)
            ds.set_image(image)
            ds.append_message(role=ds.roles[0], message=prompt)
            return ds.to_model_input()

        rgb_inputs, t_inputs = make_inputs(rgb_square), make_inputs(thermal_square)
        if not torch.equal(rgb_inputs["input_ids"], t_inputs["input_ids"]):
            raise ValueError("RGB/T prompts did not produce identical native Shikra tokens")
        rgb_tensor = rgb_inputs["images"].to(device=self.device, dtype=torch.float16)
        t_tensor = t_inputs["images"].to(device=self.device, dtype=torch.float16)
        if rgb_tensor.shape != t_tensor.shape:
            raise ValueError(f"Processed RGB/T tensor shapes differ: {rgb_tensor.shape} vs {t_tensor.shape}")

        target_layer = int(getattr(self.model.config, "mm_vision_select_layer", -2))
        self.vision_calls = self.fusion_calls = self.projector_checks = 0
        original_forward = self.tower.forward
        state = {"thermal": t_tensor, "merged": None}

        def fused_forward(_tower, images, *args, **kwargs):
            rgb_out = original_forward(images, *args, **kwargs)
            t_out = original_forward(state["thermal"], *args, **kwargs)
            rgb_states, t_states = rgb_out.hidden_states, t_out.hidden_states
            if rgb_states is None or t_states is None:
                raise RuntimeError("Shikra CLIP did not return hidden states")
            rgb_selected, t_selected = rgb_states[target_layer], t_states[target_layer]
            if rgb_selected.shape != t_selected.shape or rgb_selected.dtype != t_selected.dtype:
                raise ValueError("RGB/T selected CLIP features are not aligned")
            merged = rgb_selected + t_selected
            states = list(rgb_states); states[target_layer] = merged
            result = dataclasses.replace(rgb_out, hidden_states=tuple(states))
            state["merged"] = merged
            self.vision_calls += 2; self.fusion_calls += 1
            return result

        first_projector_input = {"value": None}
        def projector_pre_hook(_module, inputs):
            if first_projector_input["value"] is None:
                first_projector_input["value"] = inputs[0].detach()
                expected = state["merged"][:, 1:]
                if first_projector_input["value"].shape != expected.shape or not torch.equal(first_projector_input["value"], expected):
                    raise RuntimeError("Native mm_projector did not receive the raw RGB+T patch sum")
                self.projector_checks += 1

        self.tower.forward = fused_forward.__get__(self.tower, type(self.tower))
        hook = self.model.model.mm_projector.register_forward_pre_hook(projector_pre_hook)
        try:
            inputs = dict(rgb_inputs)
            inputs["images"] = rgb_tensor
            inputs["input_ids"] = inputs["input_ids"].to(self.device)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                output = self.model.generate(**inputs, use_cache=True, do_sample=False,
                    pad_token_id=self.preprocessor["text"].pad_token_id,
                    bos_token_id=self.preprocessor["text"].bos_token_id,
                    eos_token_id=self.preprocessor["text"].eos_token_id,
                    max_new_tokens=1024, num_beams=1)
            answer = self.preprocessor["text"].batch_decode(
                output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        finally:
            hook.remove(); self.tower.forward = original_forward
        box, error = decode_box(answer, width, height, self.formatter)
        audit = dict(vision_calls=self.vision_calls, fusion_calls=self.fusion_calls,
            raw_preprojector_sum_exact=state["merged"] is not None,
            projector_received_sum_exact=self.projector_checks > 0,
            selected_layer=target_layer, selected_shape=list(state["merged"].shape),
            projector_patch_shape=list(first_projector_input["value"].shape) if first_projector_input["value"] is not None else None)
        self.last_audit = audit
        if self.vision_calls != 2 or self.fusion_calls != 1 or self.projector_checks != 1:
            raise RuntimeError(f"Unexpected Shikra fusion call counts: {audit}")
        return dict(width=width, height=height, prompt=prompt, response=answer,
            pred_xyxy=box, parse_error=error, thermal_pixels_sha256=thermal_sha, fusion_audit=audit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root_data = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1]))) / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    p.add_argument("--model", type=Path, default=ROOT / "checkpoints/shikra-7b")
    p.add_argument("--clip", type=Path, default=ROOT / "checkpoints/clip-vit-large-patch14")
    p.add_argument("--data-root", type=Path, default=root_data / "image_data")
    p.add_argument("--split-root", type=Path, default=root_data / "ref_data_shuffled")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--limit", type=int)
    p.add_argument("--expected-world-size", type=int, default=8)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0: p.error("--limit must be positive")
    if args.expected_world_size not in (2, 8): p.error("Use 2 ranks for smoke or 8 for production")
    if args.output.name == "full" and (args.limit is not None or args.expected_world_size != 8):
        p.error("Canonical full output requires the complete dataset and eight ranks")
    for protected in (ROOT / "runs/custom_official_rgb/shikra/full", ROOT / "runs/custom_official_t/shikra/full"):
        if args.output.resolve() == protected.resolve(): p.error("RGB/T single-modal outputs are protected")
    rank = int(os.environ.get("RANK", "0")); local = int(os.environ.get("LOCAL_RANK", rank))
    device = local if torch.cuda.device_count() > 1 else 0
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    torch.cuda.set_device(device)
    if args.check_only:
        if rank == 0:
            plans, _, pairs = make_plans(args)
            print(json.dumps(dict(splits=len(plans), records=sum(len(x[2]) for x in plans), paired_images=len(pairs), gpu_forward=False)), flush=True)
        return
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    world = dist.get_world_size()
    if world != args.expected_world_size:
        raise ValueError(f"Expected {args.expected_world_size} local ranks, received {world}")
    if int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world:
        raise ValueError("Shikra RGB-T requires one node with all ranks local")
    plans, annotations, pairs = make_plans(args)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    main_lock = None; startup = [None]
    if rank == 0:
        try:
            main_lock = (output / ".evaluation.lock").open("a")
            fcntl.flock(main_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            commit = subprocess.check_output(["git", "-C", str(ROOT / "vendor/Shikra"), "rev-parse", "HEAD"], text=True).strip()
            if commit != SOURCE_COMMIT: raise ValueError(f"Unexpected Shikra source commit: {commit}")
            for path in (args.model / "integrity_verified.json", args.clip / "integrity_verified.json"):
                if not path.is_file(): raise FileNotFoundError(path)
            model_integrity = verify_integrity(args.model)
            clip_integrity = verify_integrity(args.clip)
            protocol = dict(model="Shikra-7B", source_commit=commit, delta_revision=DELTA_REVISION,
                merged_checkpoint_integrity_sha256=sha(args.model / "integrity_verified.json"),
                clip_integrity_sha256=sha(args.clip / "integrity_verified.json"), annotations=annotations,
                input="original RGB and original uint8 thermal first channel repeated to RGB; each independently passed through official Shikra CLIP preprocessing and Expand2square",
                fusion="raw elementwise F_RGB + F_T at native CLIP hidden_states[-2], before CLS removal and native mm_projector; frozen weights; no learned layer or scaling",
                prompt=PROMPT, phrase_policy="' '.join(str(expression).split()), exactly as accepted RGB/T callers; raw caption retained for identity",
                generation=dict(do_sample=False, max_new_tokens=1024, num_beams=1, use_cache=True),
                decode="exactly one native PlainBoxFormatter box in normalized 0..1 square-canvas coordinates; inverse Expand2square to original image; zero/multiple boxes invalid",
                precision="official FP16", sharding=f"index % {world} within each split", world_size=world,
                limit=args.limit, data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
                model_integrity=model_integrity, clip_integrity=clip_integrity,
                evaluator_sha256=sha(Path(__file__).resolve()), thermal_helper_sha256=sha(ROOT / "scripts/realvlgr1_thermal_pixels.py"),
                source_files={name: sha(ROOT / name) for name in ("vendor/Shikra/mllm/models/shikra/shikra.py", "scripts/evaluate_shikra.py", "scripts/evaluate_shikra_thermal_zenith.py")})
            path = output / "protocol.json"
            if path.exists() and json.loads(path.read_text()) != protocol: raise ValueError("RGB-T Shikra protocol mismatch")
            if not path.exists() and list(output.rglob("*_predictions.jsonl")): raise ValueError("Predictions exist without an RGB-T protocol")
            if not path.exists(): atomic_json(path, protocol)
            startup[0] = dict(ok=True)
            print(f"Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(pairs)} image pairs; source/checkpoint provenance checked; {world} ranks", flush=True)
        except Exception as exc:
            startup[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(startup, src=0)
    if not startup[0]["ok"]: raise RuntimeError(startup[0]["error"])
    shard_root = output / "shards" / str(rank); shard_root.mkdir(parents=True, exist_ok=True)
    rank_lock = (shard_root / ".evaluation.lock").open("a")
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    runtime = None
    for dataset, split, expected, full in plans:
        assigned = [row for row in expected if row["index"] % world == rank]
        path = shard_root / dataset / f"{split}_predictions.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True); check_rows(rows, expected, path, rank, world)
        print(f"[GPU{local}] {dataset}/{split}: resuming {len(rows)}/{len(assigned)} (index % {world} == {rank})", flush=True)
        if len(rows) < len(assigned) and runtime is None:
            runtime = Runtime(args.model, args.clip, f"cuda:{device}")
            atomic_json(shard_root / "runtime.json", dict(python=sys.executable, torch=torch.__version__, rank=rank,
                world_size=world, device=device, parameters=sum(x.numel() for x in runtime.model.parameters()), precision="FP16"))
        with path.open("a", encoding="utf-8") as stream:
            for pos in range(len(rows), len(assigned)):
                meta = assigned[pos]; rgb_path_value, thermal_path = pairs[meta["filename"]]
                started = time.perf_counter()
                result = runtime.infer(rgb_path_value, thermal_path, meta["caption"])
                torch.cuda.synchronize(device)
                score = float(box_iou_float32(result["pred_xyxy"], meta["gt_xyxy"])) if result["pred_xyxy"] is not None else 0.
                row = dict(meta, **result, iou=score, thermal_mode="uint8-first-channel-repeat3", rank=rank,
                           fusion="F_RGB + F_T before native mm_projector", predictor_seconds=time.perf_counter()-started)
                check_rows([row], [meta], path, rank, world)
                append_row(stream, row); rows.append(row)
                if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(assigned):
                    current = summary(rows, len(assigned))
                    print(f"[GPU{local}] {dataset}/{split} {len(rows)}/{len(assigned)} Acc50={100*current['acc50']:.2f} Acc70={100*current['acc70']:.2f} invalid={current['invalid']} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        atomic_json(path.parent / "complete.json", dict(rank=rank, records=len(rows), complete=len(rows) == len(assigned)))
    dist.barrier()
    merged = [None]
    if rank == 0:
        try:
            merge(output, plans, world); merged[0] = dict(ok=True)
            print(f"Shikra RGB-T {world}-rank merge complete", flush=True)
        except Exception as exc:
            merged[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(merged, src=0)
    if not merged[0]["ok"]: raise RuntimeError("Merge failed: " + merged[0]["error"])
    dist.barrier()
    rank_lock.close()
    if main_lock is not None: main_lock.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized(): dist.destroy_process_group()
