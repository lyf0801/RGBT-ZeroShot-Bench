#!/usr/bin/env python3
"""thermal-only zero-shot grounding with the official Lenna-7B checkpoint."""
import argparse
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

DATA=ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
from lenna_thermal_runtime_zenith import resolve_image
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '94be18f4f00d07877e615bcd9a932ca8189f4f76'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/lenna-7b')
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
    for name in ('config.json', 'generation_config.json', 'attn_weight.pt',
                 'tokenizer_config.json', 'tokenizer.model', 'pytorch_model.bin.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'mtgv/Lenna-7B' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official Lenna revision')
    shard_names = set(json.loads((a.model / 'pytorch_model.bin.index.json').read_text())['weight_map'].values())
    shard_names.add('attn_weight.pt')
    if not shard_names.issubset(integrity.get('sha256', {})):
        raise ValueError('Not all model weight shards have a verified SHA256')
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
                image_path = resolve_image(a.data_root,rec[0])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
            hashes[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds, sp, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return

    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
    for name,h in integrity['sha256'].items():
        if sha256(a.model/name)!=h:raise ValueError('Checkpoint SHA mismatch: '+name)
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from lenna_thermal_runtime_zenith import Runtime

    settings = dict(model='mtgv/Lenna-7B', revision=REVISION, checkpoint_integrity=integrity,
        input_modality='T', source_commit='e4542da468d02dc5944aa9d87e260d7c55b2e57c',
        preprocessing='unchanged official chat.py CLIP224 + MMDet Resize(scale=(800,1333),keep_ratio=True); original uint8 thermal channel repeated3 input; no external224',
        prompt='official llava_v1 conversation: Please detect the {original expression} in this image.',
        output='native detection xyxy original pixels, select highest native score, retain all candidates; no GT selection',
        visualization_threshold='official .3 is visualization only; no score threshold for top1 grounding evaluation',
        precision='FP32 per official chat.py; no quantization/autocast',
        generation=dict(max_new_tokens=512,num_beams=1,do_sample=False,use_cache=False),
        invalid_policy='missing or multiple DET tokens, missing/nonfinite/degenerate/out-of-range native box count as miss',
        runtime_versions={n:importlib.metadata.version(n) for n in ('torch','transformers','mmcv','mmdet','mmengine')},
        auxiliary_checkpoints=dict(clip=json.loads((ROOT/'checkpoints/clip-vit-large-patch14/integrity_verified.json').read_text()),bert=json.loads((ROOT/'checkpoints/bert-base-uncased/download_provenance.json').read_text())),
        official_source_sha256={str(f.relative_to(ROOT/'vendor/Lenna_zenith')):sha256(f) for f in sorted((ROOT/'vendor/Lenna_zenith').rglob('*.py'))},
        evaluator_sha256=sha256(Path(__file__).resolve()),runtime_sha256=sha256(ROOT/'scripts/lenna_runtime_zenith.py'),thermal_runtime_sha256=sha256(ROOT/'scripts/lenna_thermal_runtime_zenith.py'),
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
            if row.get('modality')!='T' or row.get('index') != i*a.num_shards+a.shard_id or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt or row.get('caption') != str(rec[3]):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get('candidate_boxes', [])) > 1); iou_sum += iou
        if n < len(records) and model is None:
            model = Runtime(a.model,a.device,ROOT)
            atomic_json(a.output/'loading_info.json',model.loading)
            print('Strict official checkpoint and attention loading passed',flush=True)
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = resolve_image(a.data_root,rec[0])
                with Image.open(image_path) as im:
                    image = im.convert('RGB')
                w, h = image.size
                phrase = str(rec[3])
                result = model(image_path,phrase)
                pred,error,candidates = result['pred_xyxy'],result['parse_error'],result['candidate_boxes']
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out,dict(index=i*a.num_shards+a.shard_id,filename=rec[0],caption=phrase,
                    width=w,height=h,gt_xyxy=gt,iou=iou,**result))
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
