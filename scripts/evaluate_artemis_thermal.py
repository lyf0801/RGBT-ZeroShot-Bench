#!/usr/bin/env python3
"""Artemis-3B thermal-only zero-shot evaluation; one GPU, original pixels."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import tempfile
from collections import Counter
import numpy as np
import re
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA_HOME = Path(os.environ.get('ZENITH_DATA_HOME', str(ROOT.parents[1])))
DATA = DATA_HOME / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '9e498d4a34f9c477df15f1714f4ec6f6c6e3d8fd'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def resolve_image(path):
    if path.is_file():
        return path
    if path.is_symlink():
        old = os.readlink(path)
        if old.startswith('../../'):
            relocated = DATA_HOME / old[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def thermal_triplicate(path):
    with Image.open(path) as image:
        mode = image.mode
        if mode not in ('L', 'RGB', 'RGBA'):
            raise ValueError(f'Unsupported stored thermal mode {mode}: {path}')
        array = np.asarray(image)
    channel = array[..., 0] if array.ndim == 3 else array
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError(f'Expected uint8 thermal first channel: {path}; no implicit bit-depth conversion')
    repeated = np.ascontiguousarray(np.repeat(channel[..., None], 3, axis=2))
    return repeated, mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/artemis-3b')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true', help='Identical T protocol resumes automatically')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    a = p.parse_args()
    if a.num_shards != 1 or a.shard_id != 0:
        p.error('This thermal entry uses one GPU and one process')
    if a.output.resolve().is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        p.error('Thermal evaluation cannot write inside historical RGB outputs')
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        p.error('Require num-shards >= 1 and 0 <= shard-id < num-shards')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    for name in ('model-00001-of-00002.safetensors', 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'wayneicloud/Artemis-3B' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official artemis revision')
    weight_files = sorted(a.model.glob('*.safetensors'))
    if not weight_files or any(f.name not in integrity.get('sha256', {}) for f in weight_files):
        raise ValueError('All model shards require official SHA256 verification')
    plans, hashes, thermal_images = [], {}, {}
    image_root = a.data_root / 'rgbtvg/rgbtvg-images/all'
    for ds in a.datasets:
        for sp in a.splits:
            ann = split_path(a.split_root, ds, sp)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            records = records[a.shard_id::a.num_shards]
            for rec in records:
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
                filename = str(rec[0])
                thermal_images.setdefault(filename, (resolve_image(image_root/'ir'/filename), resolve_image(image_root/'rgb'/filename)))
            hashes[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds, sp, records, total))
    modes, dimensions = Counter(), Counter()
    for filename, (thermal_path, rgb_path) in thermal_images.items():
        with Image.open(thermal_path) as image:
            mode, size = image.mode, image.size
            if mode not in ('L','RGB','RGBA'):
                raise ValueError(f'Unsupported stored thermal mode {mode}: {thermal_path}')
        with Image.open(rgb_path) as rgb:
            if rgb.size != size:
                raise ValueError(f'RGB/T size mismatch for {filename}: {rgb.size} vs {size}')
        modes[mode] += 1; dimensions[str(size)] += 1
    preflight = dict(input_modality='T', splits=len(plans), records=sum(len(x[2]) for x in plans), unique_images=len(thermal_images), paired_dimensions_verified=True, thermal_storage_modes=dict(modes), original_dimensions=dict(dimensions))
    print('Artemis-3B: modality=T; original uint8 thermal first channel repeated 3x; one GPU, batch=1', flush=True)
    print(f'Preflight passed: {len(plans)} splits, {preflight["records"]} records, {len(thermal_images)} unique paired images; modes={dict(modes)}', flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.check_only:
        atomic_json(a.output/'thermal_preflight.json', preflight)
        return

    a.output = a.output.resolve()
    # Resume only after the exact T protocol below matches.
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_json(a.output/'thermal_preflight.json', preflight)
    from artemis_runtime_zenith import Runtime
    import qwen_vl_utils.vision_process as vision_process

    settings = dict(model='wayneicloud/Artemis-3B', revision=REVISION, checkpoint_integrity=integrity,
        input_modality='T', thermal_representation='first stored uint8 thermal channel repeated as [T,T,T]; original resolution; no pseudocolor/equalization/windowing or thermal training', source_revision=(ROOT/'configs/references/artemis/source_commit.txt').read_text().strip(),
        preprocessing='lossless PNG of [T,T,T] at original resolution -> unchanged RGB Runtime and official processor; no external resize/padding',
        historical_rgb_protocol_sha256=sha256(ROOT/'runs/custom_official_rgb/artemis/full/protocol.json'),
        official_inference_sha256=sha256(ROOT/'vendor/Artemis_zenith/infer_artemis.py'),
        vision_utils_sha256=sha256(Path(vision_process.__file__)),
        bootstrap_sha256=sha256(ROOT/'scripts/artemis_thermal_bootstrap_zenith.py'),
        prompt='official inference_hbb.py grounding prompt; see pinned source',
        output='native final box converted to original image xyxy; no GT selection', precision='official BF16 Flash Attention 2',
        generation=dict(do_sample=False,num_beams=1,max_new_tokens=1024,use_cache=True),
        runtime_versions={name:importlib.metadata.version(name) for name in ('torch','transformers','flash-attn')},
        evaluator_sha256=sha256(Path(__file__).resolve()),runtime_sha256=sha256(ROOT/'scripts/artemis_runtime_zenith.py'),
        annotations=hashes,limit=a.limit,num_shards=a.num_shards,shard_id=a.shard_id,
        iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(protocol, settings)
    temporary = tempfile.TemporaryDirectory(prefix='artemis_t_', dir=os.environ.get('TMPDIR', str(a.output)))
    thermal_input = Path(temporary.name)/'thermal.png'
    model = processor = None
    metrics_path = a.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds, sp, records, total in plans:
        pred_path = a.output / ds / f'{sp}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(pred_path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {pred_path}')
        n = c50 = c70 = invalid = multiple = 0
        iou_sum = 0.0
        for i, row in enumerate(rows):
            rec = records[i]
            gt = gt_box(rec)
            if row.get('index') != i*a.num_shards+a.shard_id or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt or row.get('caption') != str(rec[3]):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            if row.get('input_modality') != 'T' or row.get('thermal_representation') != 'first_channel_repeat3_uint8':
                raise ValueError(f'Resume thermal modality mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get('candidate_boxes', [])) > 1); iou_sum += iou
        if n < len(records) and model is None:
            model = Runtime(a.model,a.device,ROOT)
            atomic_json(a.output/'loading_info.json',model.loading)
            print('Strict official Artemis checkpoint loading passed; unchanged RGB inference Runtime',flush=True)
            atomic_json(a.output/'runtime.json',dict(device=a.device,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(a.device),input_modality='T',batch_size=1))
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                thermal_path, _ = thermal_images[str(rec[0])]
                array, mode = thermal_triplicate(thermal_path)
                h, w = array.shape[:2]
                Image.fromarray(array).save(thermal_input, format='PNG')
                with Image.open(thermal_input) as decoded:
                    if decoded.mode != 'RGB' or not np.array_equal(np.asarray(decoded), array):
                        raise ValueError('Lossless thermal transport pixel mismatch')
                phrase = str(rec[3])
                if str(a.device).startswith('cuda'):
                    torch.cuda.synchronize(a.device)
                inference_started = time.perf_counter()
                result = model(thermal_input,phrase)
                if str(a.device).startswith('cuda'):
                    torch.cuda.synchronize(a.device)
                inference_seconds = time.perf_counter() - inference_started
                pred,error,candidates = result['pred_xyxy'],result['parse_error'],result['candidate_boxes']
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out,dict(index=i*a.num_shards+a.shard_id,filename=rec[0],caption=phrase,
                    width=w,height=h,gt_xyxy=gt,iou=iou,input_modality='T',thermal_representation='first_channel_repeat3_uint8',thermal_mode=mode,repeated_channels_identical=True,thermal_file_sha256=sha256(thermal_path),input_pixels_sha256=hashlib.sha256(array.tobytes()).hexdigest(),inference_seconds=inference_seconds,**result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(pred is None); multiple += int(len(candidates) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total, shard_complete=n == len(records),
            correct50=c50, correct70=c70, invalid=invalid, multi_box_responses=multiple, acc50=c50/max(n, 1),
            acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    temporary.cleanup()
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
