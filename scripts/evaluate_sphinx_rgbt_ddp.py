#!/usr/bin/env python3
"""SPHINX-v2-1k RGB-T inference with per-rank model replicas and sample sharding."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "vendor/LLaMA2-Accessory"), str(ROOT / "scripts")]
from datasets.rgbt_grounding import split_path
from realvlgr1_thermal_pixels import resolve_image, thermal_image
from rexseek_resume import append_row, atomic_json, read_rows
from sphinx_runtime import PROMPT, SOURCE_COMMIT, parse_box
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ("rgbtvg_flir", "rgbtvg_m3fd", "rgbtvg_mfad")
SPLITS = ("train", "val", "test", "testA", "testB", "testC")
WEIGHT_HASHES = {
    "consolidated.00-of-02.model.pth": "3e789ca71a6a25c253c086cba983610379c143ed1ec045e979014f12da0027d9",
    "consolidated.01-of-02.model.pth": "84b8cfbe6b1baa90ddd60f13ffd76f00b17c4e34e0c94a42a82f87b1cc3b295a",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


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
            total = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                filename, caption = str(record[0]), str(record[3])
                if not caption.strip():
                    raise ValueError(f"Empty expression: {annotation}:{index}")
                if filename not in pairs:
                    rgb, thermal = rgb_path(args.data_root, filename), resolve_image(args.data_root, filename)
                    with Image.open(rgb) as image_rgb, Image.open(thermal) as image_t:
                        if image_rgb.size != image_t.size:
                            raise ValueError(f"RGB/T image geometry differs: {filename}")
                    pairs[filename] = (str(rgb), str(thermal))
                expected.append(dict(dataset=dataset, split=split, index=index, filename=filename,
                    caption=caption, gt_xyxy=gt_box(record), input_modality="RGB+T"))
            annotations[f"{dataset}/{split}"] = sha(annotation)
            plans.append((dataset, split, expected, total))
    return plans, annotations, pairs


def summary(rows, full):
    ious = [float(row["iou"]) for row in rows]
    return dict(n=len(rows), full_split_n=full, complete=len(rows) == full,
        correct50=sum(iou >= .5 for iou in ious), correct70=sum(iou >= .7 for iou in ious),
        invalid=sum(row.get("pred_xyxy") is None for row in rows),
        acc50=sum(iou >= .5 for iou in ious) / max(len(ious), 1),
        acc70=sum(iou >= .7 for iou in ious) / max(len(ious), 1),
        mean_iou=sum(ious) / max(len(ious), 1))


def write_jsonl(path, rows):
    tmp = path.with_name(path.name + ".merge.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def verify_rows(rows, expected, path, rank, world):
    assigned = [item for item in expected if item["index"] % world == rank]
    if len(rows) > len(assigned):
        raise ValueError(f"Too many cached rank rows: {path}")
    for pos, row in enumerate(rows):
        meta = assigned[pos]
        if any(row.get(key) != meta[key] for key in
               ("dataset", "split", "index", "filename", "caption", "gt_xyxy", "input_modality")):
            raise ValueError(f"Resume identity mismatch: {path}:{pos}")
        audit = row.get("fusion_audit", {})
        if audit.get("vision_calls") != 2 or audit.get("view_count") != 5:
            raise ValueError(f"Unexpected SPHINX fusion call/view count: {path}:{pos}")
        if audit.get("all_five_view_sums_exact") is not True or audit.get("first_decoder_image_tokens_exact") is not True:
            raise ValueError(f"SPHINX fusion did not reach the native decoder: {path}:{pos}")
        if row.get("prompt") != PROMPT.format(meta["caption"]) or row.get("fusion") != "corresponding five-view projected tokens: RGB + T":
            raise ValueError(f"Prompt/fusion differs from protocol: {path}:{pos}")
        pred = row.get("pred_xyxy")
        if pred is not None and (len(pred) != 4 or not all(math.isfinite(v) for v in pred)
                                 or pred[2] <= pred[0] or pred[3] <= pred[1]):
            raise ValueError(f"Invalid box: {path}:{pos}")
        score = float(box_iou_float32(pred, meta["gt_xyxy"])) if pred is not None else 0.
        if abs(float(row.get("iou", -1)) - score) > 1e-6:
            raise ValueError(f"Cached IoU mismatch: {path}:{pos}")


def merge(output, plans, world):
    metrics = {}
    for dataset, split, expected, full in plans:
        merged, seen = [], set()
        for rank in range(world):
            shard = output / "shards" / str(rank) / dataset / f"{split}_predictions.jsonl"
            rows = read_rows(shard, repair_tail=False)
            verify_rows(rows, expected, shard, rank, world)
            assigned = [item for item in expected if item["index"] % world == rank]
            if len(rows) != len(assigned):
                raise ValueError(f"Incomplete shard {rank}: {dataset}/{split} {len(rows)}/{len(assigned)}")
            for row in rows:
                if row["index"] in seen:
                    raise ValueError(f"Duplicate index during merge: {dataset}/{split}/{row['index']}")
                seen.add(row["index"]); merged.append(row)
        if len(seen) != len(expected):
            raise ValueError(f"Missing sample indices: {dataset}/{split}")
        merged.sort(key=lambda row: row["index"])
        destination = output / dataset / f"{split}_predictions.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True); write_jsonl(destination, merged)
        metrics.setdefault(dataset, {})[split] = summary(merged, full) | {"prediction_file": str(destination)}
    atomic_json(output / "metrics.json", metrics)
    atomic_json(output / "complete.json", dict(
        complete=all(item["complete"] for splits in metrics.values() for item in splits.values()),
        world_size=world, sharding=f"sample index % {world} within each split; one complete model replica per rank"))


class SphinxRGBTRuntime:
    def __init__(self, checkpoint, device, mp_group):
        from SPHINX import SPHINXModel
        self.model = SPHINXModel.from_pretrained(pretrained_path=str(checkpoint), with_visual=True,
            mp_group=mp_group, dtype=torch.bfloat16, device="cuda").eval()
        self.model.requires_grad_(False)
        self.device = torch.device(device)
        if getattr(self.model.llma, "image_size", None) != 448:
            raise ValueError(f"Expected SPHINX-1k 448 input, found {self.model.llma.image_size}")
        self.transform = self._get_transform()
        self.fusion_counts = 0
        self.last_audit = {}

    @staticmethod
    def _get_transform():
        from accessory.data.transform import get_transform
        return get_transform("padded_resize", 448)

    def __call__(self, rgb_path_value, thermal_path, phrase):
        from accessory.data.conversation import default_conversation

        with Image.open(rgb_path_value) as source:
            rgb = source.convert("RGB")
        thermal, thermal_sha = thermal_image(thermal_path)
        if rgb.size != thermal.size:
            raise ValueError("RGB/T dimensions differ before SPHINX preprocessing")
        width, height = rgb.size
        rgb_tensor = self.transform(rgb).to(list(self.model.parameters())[0])
        t_tensor = self.transform(thermal).to(list(self.model.parameters())[0])
        if rgb_tensor.shape != t_tensor.shape or rgb_tensor.dtype != t_tensor.dtype:
            raise ValueError("SPHINX preprocessed RGB/T tensors are not aligned")
        prompt = PROMPT.format(phrase)
        conv = default_conversation()
        conv.load_qas([[prompt, None]])
        formatted_prompt = conv.get_prompt()
        conv_sep = conv.response_end_signal

        llma = self.model.llma
        original_encode = llma.encode_image
        original_forward_inference = llma.forward_inference
        state = {"thermal": t_tensor.unsqueeze(0), "rgb_views": None, "summed_views": None,
                 "decoder_checked": False, "rgb_batch": None}
        self.fusion_counts = 0

        def encode_pair(rgb_batch):
            if state["rgb_batch"] is rgb_batch and state["summed_views"] is not None:
                return state["summed_views"]
            rgb_views = original_encode(rgb_batch)
            t_batch = state["thermal"].to(device=rgb_batch.device, dtype=rgb_batch.dtype)
            t_views = original_encode(t_batch)
            if len(rgb_views) != 5 or len(t_views) != 5:
                raise RuntimeError(f"SPHINX llama_ens5 must return five view chunks, got {len(rgb_views)} and {len(t_views)}")
            if any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                   for a, b in zip(rgb_views, t_views)):
                raise ValueError("SPHINX RGB/T per-view projected feature shapes differ")
            summed = [a + b for a, b in zip(rgb_views, t_views)]
            if not all(torch.equal(result, a + b) for result, a, b in zip(summed, rgb_views, t_views)):
                raise RuntimeError("SPHINX raw RGB+T feature addition check failed")
            state["rgb_views"] = rgb_views
            state["summed_views"] = summed
            state["rgb_batch"] = rgb_batch
            self.fusion_counts += 1
            return summed

        def checked_forward_inference(tokens, start_pos, image=None):
            if image is not None:
                if start_pos != 0:
                    raise RuntimeError("SPHINX fusion must occur on the initial image prefill")
                encode_pair(image)
                expected_image_tokens = torch.cat([
                    torch.cat((llma.start_img.expand(view.shape[0], -1, -1), view,
                               llma.end_img.expand(view.shape[0], -1, -1)), dim=1)
                    for view in state["summed_views"]
                ], dim=1)
                state["expected_image_tokens"] = expected_image_tokens
            logits = original_forward_inference(tokens, start_pos, image=image)
            return logits

        def first_layer_hook(_module, inputs, kwargs):
            if state["decoder_checked"] or state.get("expected_image_tokens") is None:
                return
            hidden = inputs[0]
            expected = state["expected_image_tokens"].to(device=hidden.device, dtype=hidden.dtype)
            observed = hidden[:, 1:1 + expected.shape[1], :]
            if observed.shape != expected.shape or not torch.equal(observed, expected):
                raise RuntimeError("Native SPHINX first decoder layer did not receive all five fused view tokens")
            state["decoder_checked"] = True

        hook = llma.layers[0].register_forward_pre_hook(first_layer_hook, with_kwargs=True)
        llma.encode_image = encode_pair
        llma.forward_inference = checked_forward_inference
        try:
            torch.manual_seed(1); np.random.seed(1)
            with torch.inference_mode():
                answers = self.model.generate(prompts=[formatted_prompt], images=rgb_tensor.unsqueeze(0),
                    max_gen_len=30, temperature=0.1, top_p=0.75, additional_stop_symbols=[conv_sep])
            response = answers[0]
        finally:
            hook.remove()
            llma.encode_image = original_encode
            llma.forward_inference = original_forward_inference
        pred = parse_box(response, width, height)
        audit = dict(vision_calls=2 * self.fusion_counts, fusion_pairs=self.fusion_counts, view_count=5,
            all_five_view_sums_exact=state["summed_views"] is not None,
            first_decoder_image_tokens_exact=state["decoder_checked"],
            per_view_shapes=[list(view.shape) for view in state["summed_views"] or []],
            fusion_boundary="after native qformer_proj/visual_proj and native stream concat; corresponding view tokens before start/end image tokens")
        self.last_audit = audit
        if self.fusion_counts != 1 or not audit["first_decoder_image_tokens_exact"]:
            raise RuntimeError(f"SPHINX RGB-T did not complete fusion/decoder assertions: {audit}")
        return dict(width=width, height=height, prompt=prompt, formatted_prompt=formatted_prompt,
            response=response, pred_xyxy=pred, fusion_audit=audit, thermal_pixels_sha256=thermal_sha)


def validate_checkpoint(model_dir):
    integrity_path = model_dir / "integrity_verified.json"
    integrity = json.loads(integrity_path.read_text())
    if integrity.get("repo") != "Alpha-VLLM/LLaMA2-Accessory" or integrity.get("revision") != "3a2dd5e1ae911312aad5be7fe61206da2167064a":
        raise ValueError("Unexpected official SPHINX-v2-1k checkpoint provenance")
    if any(integrity.get("sha256", {}).get(name) != digest for name, digest in WEIGHT_HASHES.items()):
        raise ValueError("SPHINX weights are not the verified official v2-1k checkpoint")
    for name, digest in WEIGHT_HASHES.items():
        if sha(model_dir / name) != digest:
            raise ValueError(f"SPHINX checkpoint SHA256 mismatch: {name}")
    for name in ("config.json", "meta.json", "tokenizer.model"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    meta = json.loads((model_dir / "meta.json").read_text())
    if meta.get("llama_type") != "llama_ens5":
        raise ValueError(f"Expected llama_ens5 checkpoint, got {meta.get('llama_type')}")
    return integrity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default_data = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1]))) / "RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
    p.add_argument("--model", type=Path, default=ROOT / "checkpoints/sphinx-v2-1k")
    p.add_argument("--data-root", type=Path, default=default_data / "image_data")
    p.add_argument("--split-root", type=Path, default=default_data / "ref_data_shuffled")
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
        p.error("Canonical full requires complete data and eight ranks")
    for protected in (ROOT / "runs/custom_official_rgb/sphinx/full", ROOT / "runs/custom_official_t/sphinx/full"):
        if args.output.resolve() == protected.resolve(): p.error("RGB/T single-modal outputs are protected")
    rank = int(os.environ.get("RANK", "0")); local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    device = local_rank if torch.cuda.device_count() > 1 else 0
    torch.cuda.set_device(device)
    if args.check_only:
        if rank == 0:
            plans, _, pairs = make_plans(args)
            print(json.dumps(dict(splits=len(plans), records=sum(len(item[2]) for item in plans),
                                  paired_images=len(pairs), gpu_forward=False)), flush=True)
        return
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    world = dist.get_world_size()
    if world != args.expected_world_size:
        raise ValueError(f"Expected {args.expected_world_size} local ranks, got {world}")
    if int(os.environ.get("LOCAL_WORLD_SIZE", world)) != world:
        raise ValueError("SPHINX RGB-T launcher requires one node with all model replicas local")
    plans, annotations, pairs = make_plans(args)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    main_lock = None; startup = [None]
    if rank == 0:
        try:
            main_lock = (output / ".evaluation.lock").open("a")
            fcntl.flock(main_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            actual_commit = subprocess.check_output(["git", "-C", str(ROOT / "vendor/LLaMA2-Accessory"), "rev-parse", "HEAD"], text=True).strip()
            if actual_commit != SOURCE_COMMIT:
                raise ValueError(f"Unexpected SPHINX source commit: {actual_commit}")
            integrity = validate_checkpoint(args.model)
            protocol = dict(model="SPHINX-v2-1k", source_commit=actual_commit, checkpoint=integrity,
                input="original RGB and original uint8 thermal first channel repeated3; author padded_resize 448x448; full image plus four native 224 crops",
                fusion="same frozen checkpoint; independently run full five-view QFormer/CLIP/ConvNeXt-XXL/DINOv2; native qformer_proj/visual_proj and native feature concat; add corresponding projected view token features before native image boundary tokens and Llama",
                prompt=PROMPT, generation=dict(max_gen_len=30, temperature=0.1, top_p=0.75, seed=1),
                decoder="native SPHINX conv_v1_2 prompt and generate; first emitted bracket box; no GT selection; normalized square-canvas coordinates inverse-mapped with native integer centering, no clipping",
                precision="official BF16; no quantization", view_order=["full", "top_left", "top_right", "bottom_left", "bottom_right"],
                replica_design="one complete frozen model replica per rank; FairScale model-parallel singleton per rank; samples sharded by index modulo world size per split",
                sharding=f"index % {world} per split", world_size=world, limit=args.limit, annotations=annotations,
                data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
                evaluator_sha256=sha(Path(__file__).resolve()), runtime_sha256=sha(ROOT / "scripts/sphinx_runtime.py"),
                thermal_helper_sha256=sha(ROOT / "scripts/realvlgr1_thermal_pixels.py"),
                source_sha256={name: sha(ROOT / name) for name in ("vendor/LLaMA2-Accessory/accessory/model/LLM/llama_ens5.py", "vendor/LLaMA2-Accessory/SPHINX/sphinx.py", "vendor/LLaMA2-Accessory/accessory/model/meta.py")},
                torch=torch.__version__, numpy=np.__version__)
            path = output / "protocol.json"
            if path.exists() and json.loads(path.read_text()) != protocol:
                raise ValueError("SPHINX RGB-T protocol mismatch")
            if not path.exists() and list(output.rglob("*_predictions.jsonl")):
                raise ValueError("Predictions exist without a protocol")
            if not path.exists(): atomic_json(path, protocol)
            startup[0] = dict(ok=True)
            print(f"Preflight passed: {len(plans)} splits, {sum(len(item[2]) for item in plans)} expressions, {len(pairs)} image pairs; source/checkpoint SHA256 verified; {world} complete model replicas", flush=True)
        except Exception as exc:
            startup[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(startup, src=0)
    if not startup[0]["ok"]: raise RuntimeError(startup[0]["error"])
    singleton_groups = [dist.new_group(ranks=[replica_rank]) for replica_rank in range(world)]
    model_group = singleton_groups[rank]
    shard_root = output / "shards" / str(rank); shard_root.mkdir(parents=True, exist_ok=True)
    rank_lock = (shard_root / ".evaluation.lock").open("a")
    fcntl.flock(rank_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    runtime = None
    for dataset, split, expected, full in plans:
        assigned = [item for item in expected if item["index"] % world == rank]
        path = shard_root / dataset / f"{split}_predictions.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True); verify_rows(rows, expected, path, rank, world)
        print(f"[GPU{local_rank}] {dataset}/{split}: resuming {len(rows)}/{len(assigned)} (index % {world} == {rank})", flush=True)
        if len(rows) < len(assigned) and runtime is None:
            runtime = SphinxRGBTRuntime(args.model, f"cuda:{device}", model_group)
            atomic_json(shard_root / "runtime.json", dict(rank=rank, world_size=world, device=device,
                replica="complete llama_ens5 with singleton model-parallel group", dtype="BF16",
                parameters=sum(param.numel() for param in runtime.model.parameters())))
        with path.open("a", encoding="utf-8") as stream:
            for pos in range(len(rows), len(assigned)):
                meta = assigned[pos]; rgb_value, thermal_value = pairs[meta["filename"]]
                started = time.perf_counter()
                result = runtime(rgb_value, thermal_value, meta["caption"])
                torch.cuda.synchronize(device)
                score = float(box_iou_float32(result["pred_xyxy"], meta["gt_xyxy"])) if result["pred_xyxy"] is not None else 0.
                row = dict(meta, **result, iou=score, thermal_mode="uint8-first-channel-repeat3",
                    rank=rank, fusion="corresponding five-view projected tokens: RGB + T",
                    predictor_seconds=time.perf_counter() - started)
                verify_rows([row], [meta], path, rank, world)
                append_row(stream, row); rows.append(row)
                if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(assigned):
                    current = summary(rows, len(assigned))
                    print(f"[GPU{local_rank}] {dataset}/{split} {len(rows)}/{len(assigned)} Acc50={100*current['acc50']:.2f} Acc70={100*current['acc70']:.2f} invalid={current['invalid']} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        atomic_json(path.parent / "complete.json", dict(rank=rank, records=len(rows), complete=len(rows) == len(assigned)))
    dist.barrier()
    merged = [None]
    if rank == 0:
        try:
            merge(output, plans, world); merged[0] = dict(ok=True)
            print(f"SPHINX RGB-T {world}-replica merge complete", flush=True)
        except Exception as exc:
            merged[0] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(merged, src=0)
    if not merged[0]["ok"]: raise RuntimeError("SPHINX merge failed: " + merged[0]["error"])
    dist.barrier()
    rank_lock.close()
    if main_lock is not None: main_lock.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized(): dist.destroy_process_group()
