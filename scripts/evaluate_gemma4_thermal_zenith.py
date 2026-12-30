#!/usr/bin/env python3
"""Gemma4-E4B thermal evaluation using unchanged native RGB runtime."""
import os,tempfile
import numpy as np
import argparse
import fcntl
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from datasets.rgbt_grounding import split_path
from evaluate_youtuvl_zenith import DATASETS, SPLITS, gt_box, resolve_image
from rexseek_resume import append_row, atomic_json, read_rows
from gemma4_integrity_zenith import SPECS, sha256, verify
from gemma4_runtime_zenith import PROMPT, DECODE, CHAT, sample_seed
from verify_mllm_zero_shot import box_iou_float32

def thermal_path(root,name):
    p=root/"rgbtvg/rgbtvg-images/all/ir"/name
    if p.is_file(): return p
    if p.is_symlink():
        old=os.readlink(p)
        if old.startswith("../../"):
            moved=Path(os.environ["ZENITH_HOME"])/old[len("../../"):]
            if moved.is_file(): return moved
    raise FileNotFoundError(p)

def thermal_pixels(path):
    with Image.open(path) as im:
        mode=im.mode
        if mode not in ("L","RGB","RGBA"): raise ValueError(f"Unsupported thermal mode {mode}")
        x=np.asarray(im)
    x=x[...,0] if x.ndim==3 else x
    if x.ndim!=2 or x.dtype!=np.uint8: raise ValueError("Expected stored uint8 thermal channel")
    return np.ascontiguousarray(np.repeat(x[...,None],3,axis=2)),mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-key', choices=SPECS, required=True)
    p.add_argument('--model', type=Path)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split-root', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.model_key!="gemma4_e4b": p.error("This thermal evaluator supports Gemma4-E4B only")
    if a.output.resolve().is_relative_to((ROOT/"runs/custom_official_rgb").resolve()): p.error("Historical RGB output protected")
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        p.error('Invalid shard id/count')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    model = a.model or ROOT / 'checkpoints' / SPECS[a.model_key]['directory']
    integrity = verify(a.model_key, model, ROOT)
    plans, annotation_hashes, images = [], {}, {}
    for ds in a.datasets:
        for sp in a.splits:
            annotation = split_path(a.split_root, ds, sp)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            selected = records[a.shard_id::a.num_shards]
            for rec in selected:
                images[str(rec[0])]=thermal_path(a.data_root,rec[0])
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {annotation}')
            annotation_hashes[f'{ds}/{sp}'] = sha256(annotation)
            plans.append((ds, sp, selected, total))
    modes={}
    for path in images.values():
        with Image.open(path) as im:
            if im.mode not in ("L","RGB","RGBA"): raise ValueError(im.mode)
            modes[im.mode]=modes.get(im.mode,0)+1
    audit=dict(splits=len(plans),records=sum(len(x[2]) for x in plans),unique_thermal_images=len(images),storage_modes=modes,input_modality="T")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.output.parent/(a.output.name+".preflight.json"),audit)
    print(f"Preflight passed: {audit}",flush=True)
    if a.check_only:
        return
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scripts = ['evaluate_gemma4_thermal_zenith.py', 'gemma4_runtime_zenith.py',
               'gemma4_integrity_zenith.py', 'gemma4_bootstrap_zenith.py',
               'run_gemma4_parallel_zenith.py', 'evaluate_youtuvl_zenith.py',
               'rexseek_resume.py', 'verify_mllm_zero_shot.py']
    source = ROOT / f'configs/references/{a.model_key}'
    settings = dict(model_key=a.model_key, **SPECS[a.model_key], integrity=integrity,
        category='general grounding-capable MLLM; Google Gemma 4 instruction model',
        modality='original-resolution T repeated3 plus complete original expression',thermal_representation="first_channel_repeat3_uint8",
        preprocessing='official checkpoint AutoProcessor defaults, repeated thermal original pixels in lossless PNG; no external resize/padding or pixel budget override',
        prompt=PROMPT, decoding_overrides=DECODE, chat_template_arguments=CHAT,
        checkpoint_generation_config=json.loads((model / 'generation_config.json').read_text()),
        decoding_note='dtype=auto, official sampled generation config unchanged except max_new_tokens=512 per Google image example; enable_thinking=False per official model-card chat API; independent per-sample seed',
        task_interface='Google object-detection prompt with the full original referring expression replacing category names; fixed first box_2d, no GT selection',
        coordinate_policy='official box_2d normalized ymin,xmin,ymax,xmax in 0-1000; map exactly once to original xyxy float pixels',
        metric='continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7; invalid predictions count in denominator',
        seed='SHA256 of 2026, model key, dataset, split, original index, filename and original expression; independent of rank/resume',
        versions={n: importlib.metadata.version(n) for n in ('torch', 'torchvision', 'transformers', 'accelerate', 'safetensors', 'Pillow', 'huggingface-hub', 'tokenizers')},
        source_sha256={name: sha256(ROOT / 'scripts' / name) for name in scripts},
        official_image_doc=dict(url='https://ai.google.dev/gemma/docs/capabilities/vision/image',
            archived_sha256='7945c12e19606ddf7ae90093a59225c89e5aa0b4d5a285ed7c6d2e3f63b5aeb0'),
        archived_official_readme_sha256='b21e4f69614ccd77baa2f3797d05311040dee07b989cb9f0d25111aa4b605b2c',
        datasets=a.datasets, splits=a.splits, annotations=annotation_hashes, limit=a.limit,
        num_shards=a.num_shards, shard_id=a.shard_id)
    protocol = a.output / 'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text()) != settings:
        raise ValueError('Protocol mismatch; do not mix model/source/annotation/decoding versions')
    if not protocol.exists():
        atomic_json(protocol, settings)
    metrics = {}
    runtime = None
    temp=tempfile.TemporaryDirectory(prefix="gemma4t_",dir=os.environ["TMPDIR"])
    thermal_input=Path(temp.name)/"thermal.png"
    for ds, sp, records, full_n in plans:
        pred_path = a.output / ds / f'{sp}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        cached = read_rows(pred_path, repair_tail=True)
        if len(cached) > len(records):
            raise ValueError(f'Too many saved predictions: {pred_path}')
        n = c50 = c70 = invalid = multiple = 0
        iou_sum = 0.
        for i, row in enumerate(cached):
            rec = records[i]
            index = i * a.num_shards + a.shard_id
            gt = gt_box(rec)
            if row.get("input_modality")!="T" or row.get("thermal_representation")!="first_channel_repeat3_uint8": raise ValueError("Resume modality mismatch")
            seed = sample_seed(a.model_key, ds, sp, index, rec[0], str(rec[3]))
            if any(row.get(k) != v for k, v in dict(index=index, filename=rec[0], caption=str(rec[3]), gt_xyxy=gt, seed=seed).items()):
                raise ValueError(f'Resume sample identity mismatch: {pred_path}:{i}')
            box = row.get('pred_xyxy')
            from gemma4_runtime_zenith import parse_boxes
            if parse_boxes(row["response"],row["width"],row["height"])["pred_xyxy"]!=box: raise ValueError("Resume parser mismatch")
            iou = box_iou_float32(box, gt) if box else 0.
            if abs(iou-row["iou"])>1e-5: raise ValueError("Resume IoU mismatch")
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(box is None); multiple += int(len(row.get('candidate_boxes', [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from gemma4_runtime_zenith import Runtime
            print(f'Loading complete official {SPECS[a.model_key]["repo"]} weights on {a.device}', flush=True)
            runtime = Runtime(a.model_key, model, a.device)
            atomic_json(a.output / 'loading_info.json', runtime.loading)
            print(f'Strict {a.model_key} official checkpoint loading passed', flush=True)
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        started = time.perf_counter()
        with pred_path.open('a', encoding='utf-8') as stream:
            for i in range(n, len(records)):
                rec = records[i]
                index = i * a.num_shards + a.shard_id
                array,mode=thermal_pixels(thermal_path(a.data_root,rec[0]))
                Image.fromarray(array,mode="RGB").save(thermal_input)
                with Image.open(thermal_input) as im:
                    if not np.array_equal(array,np.asarray(im)): raise ValueError("PNG pixel mismatch")
                height,width=array.shape[:2]
                seed = sample_seed(a.model_key, ds, sp, index, rec[0], str(rec[3]))
                result = runtime(thermal_input, str(rec[3]), seed)
                gt = gt_box(rec)
                iou = box_iou_float32(result['pred_xyxy'], gt) if result['pred_xyxy'] else 0.
                append_row(stream, dict(index=index, filename=rec[0], caption=str(rec[3]), width=width,
                    height=height,gt_xyxy=gt,iou=iou,input_modality="T",thermal_representation="first_channel_repeat3_uint8",thermal_storage_mode=mode,thermal_pixels_sha256=__import__("hashlib").sha256(array.tobytes()).hexdigest(),**result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(result['pred_xyxy'] is None)
                multiple += int(len(result['candidate_boxes']) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            shard_complete=n == len(records), correct50=c50, correct70=c70, invalid=invalid,
            multiple_box_responses=multiple, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(a.output / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
