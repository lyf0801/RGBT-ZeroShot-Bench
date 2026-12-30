#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official CoVLM-2.8B checkpoint."""
import argparse
import os, tempfile, numpy as np
import fcntl
import hashlib
import importlib.metadata
import json
import math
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
REVISION = 'ece2d81ba3a7b436559cc571244e2bed081e1b01'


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
            raise ValueError(f'Unsupported thermal mode: {mode}')
        pixels = np.asarray(image)
    channel = pixels[..., 0] if pixels.ndim == 3 else pixels
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError('Expected stored uint8 thermal first channel')
    return np.ascontiguousarray(np.repeat(channel[..., None], 3, axis=2)), mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/covlm-2.8b')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    a = p.parse_args()
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        p.error('Require num-shards >= 1 and 0 <= shard-id < num-shards')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    torch.manual_seed(2026)
    if a.num_shards != 1 or a.shard_id != 0:
        p.error('Thermal entry requires one GPU')
    if a.output.resolve().is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        p.error('Cannot overwrite historical RGB outputs')
    for name in ('checkpoint_15000.pt', 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'senfu/covlm-2.8b' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official CoVLM revision')
    if 'checkpoint_15000.pt' not in integrity.get('sha256', {}):
        raise ValueError('Model weights lack verified official SHA256')
    if sha256(a.model/'checkpoint_15000.pt') != integrity['sha256']['checkpoint_15000.pt']:
        raise ValueError('Official checkpoint SHA256 mismatch')
    plans, hashes = [], {}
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
                image_path = resolve_image(a.data_root / 'rgbtvg/rgbtvg-images/all/ir' / rec[0])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
            hashes[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds, sp, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return

    a.output = a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from covlm_runtime_zenith import Runtime

    settings = dict(model='senfu/covlm-2.8b', revision=REVISION, checkpoint_integrity=integrity,
        input_modality='T', thermal_representation='first_channel_repeat3_uint8', source_revision='d8f41af5e2968ac7be457d2895d8314989734a73',
        preprocessing='original uint8 thermal first channel repeated3; official refcoco.py square resize224 then OpenCLIP DataComp ViT-L14 processor; no GroundBench padding',
        prompt='official refcoco.py token template and expression normalization (capitalize, remove quotes/trailing periods)',
        output='official non-legacy RefCOCO: detector/NMS then retain scores >= first score * .5; select minimum language loss; scale 224 coordinates to original pixels',
        precision='official FP32 model + FP16 autocast; no weight quantization',
        generation=dict(native_forward=True,nms_threshold=.45,detector_score_threshold=.01,language_reranking=True),
        invalid_policy='no candidate/nonfinite language loss/nonfinite or degenerate selected box is a miss; out-of-bounds native coordinates retained',
        runtime_versions={n:importlib.metadata.version(n) for n in ('torch','open-clip-torch','timm','tokenizers')},
        transformers_source_version='4.34.0.dev0 official CoVLM fork',
        tokenizer_sha256=sha256(ROOT/'checkpoints/covlm-pythia-2.8b-config/tokenizer.json'),
        language_config_sha256=sha256(ROOT/'checkpoints/covlm-pythia-2.8b-config/config.json'),
        official_source_verification=json.loads((ROOT/'configs/references/covlm/source_git_blob_verification.json').read_text()),
        evaluator_sha256=sha256(Path(__file__).resolve()),runtime_sha256=sha256(ROOT/'scripts/covlm_runtime_zenith.py'),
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
    thermal_temp = tempfile.TemporaryDirectory(prefix='covlm_t_', dir=os.environ.get('TMPDIR'))
    thermal_input = Path(thermal_temp.name)/'thermal_input.png'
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
                raise ValueError('Resume modality mismatch')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get('candidate_boxes', [])) > 1); iou_sum += iou
        if n < len(records) and model is None:
            model = Runtime(a.model,a.device,ROOT)
            atomic_json(a.output/'loading_info.json',model.loading)
            print('Strict official checkpoint loading passed',flush=True)
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = resolve_image(a.data_root / 'rgbtvg/rgbtvg-images/all/ir' / rec[0])
                array, mode = thermal_triplicate(image_path)
                h,w = array.shape[:2]
                Image.fromarray(array, mode='RGB').save(thermal_input)
                with Image.open(thermal_input) as im:
                    if not np.array_equal(np.asarray(im), array):
                        raise ValueError('Thermal transport changed pixels')
                phrase = str(rec[3])
                result = model(thermal_input,phrase)
                pred,error,candidates = result['pred_xyxy'],result['parse_error'],result['candidate_boxes']
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out,dict(index=i*a.num_shards+a.shard_id,filename=rec[0],caption=phrase,
                    width=w,height=h,gt_xyxy=gt,iou=iou,input_modality='T',
                    thermal_representation='first_channel_repeat3_uint8',thermal_storage_mode=mode,
                    thermal_pixels_sha256=hashlib.sha256(array.tobytes()).hexdigest(),**result))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(pred is None); multiple += int(len(candidates) > 1); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total, shard_complete=n == len(records),
            correct50=c50, correct70=c70, invalid=invalid, multi_box_responses=multiple, acc50=c50/max(n, 1),
            acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
