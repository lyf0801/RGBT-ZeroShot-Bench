#!/usr/bin/env python3
"""Official LOCUS-2B draft-and-verify thermal zero-shot evaluation."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
LOCUS_REV = 'f393d11b2cba16ac700fa2cafb0fb053b834319e'
BASE_REV = '89644892e4d85e24eaac8bacfd4f463576704203'

from datasets.rgbt_grounding import split_path
from locus_thermal_pixels_zenith import resolve_image, thermal_png
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def parse_result(result, width, height):
    import math
    box = result.get('box')
    if box is None:
        return None, 'official_no_target'
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        return None, 'invalid_box'
    box = list(map(float, box))
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        return None, 'invalid_coordinates'
    return box, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/locus-2b')
    p.add_argument('--base-model', type=Path, default=ROOT / 'checkpoints/locus-qwen3vl-2b-base')
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    p.add_argument('--limit', type=int)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.output.resolve().is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
    if 'LOCAL_RANK' in os.environ:
        a.shard_id, a.num_shards = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
        a.device, a.output = 'cuda:' + os.environ['LOCAL_RANK'], a.output / os.environ['RANK']
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    if not 0 <= a.shard_id < a.num_shards or a.num_shards < 1:
        p.error('invalid shard id/count')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')

    manifests = {}
    for folder, repo, revision in ((a.model, 'MTalha2001/LOCUS-2B', LOCUS_REV),
                                   (a.base_model, 'Qwen/Qwen3-VL-2B-Instruct', BASE_REV)):
        manifest = json.loads((folder / 'integrity_verified.json').read_text())
        if manifest.get('repo') != repo or manifest.get('revision') != revision:
            raise ValueError(f'Wrong pinned revision for {repo}')
        for name, digest in manifest.get('sha256', {}).items():
            path = folder / name
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f'Checkpoint SHA256 mismatch: {path}')
        manifests[repo] = manifest

    plans, ann_hashes = [], {}
    for ds in a.datasets:
        for split in a.splits:
            ann = split_path(a.split_root, ds, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_count = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                image = resolve_image(a.data_root,rec[0])
                if not str(rec[3]).strip() or not image.is_file():
                    raise FileNotFoundError(f'Invalid dataset sample: {image}')
            ann_hashes[f'{ds}/{split}'] = sha256(ann)
            plans.append((ds, split, records, full_count,
                          list(range(a.shard_id, len(records), a.num_shards))))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[4]) for x in plans)} records for rank {a.shard_id}/{a.num_shards}', flush=True)
    if a.check_only:
        return

    sys_path = str(ROOT / 'vendor/LOCUS_zenith')
    import sys
    sys.path.insert(0, sys_path)
    from locus.hub import from_pretrained, ground
    from locus.models.backbone.adapters import BACKBONES
    BACKBONES['qwen3-vl-2b'] = str(a.base_model)
    official_hashes = {str(f.relative_to(ROOT / 'vendor/LOCUS_zenith')): sha256(f)
                       for f in (ROOT / 'vendor/LOCUS_zenith/locus').rglob('*.py')}
    protocol = dict(model='MTalha2001/LOCUS-2B', revision=LOCUS_REV,
        base_model='Qwen/Qwen3-VL-2B-Instruct', base_revision=BASE_REV, checkpoints=manifests,
        official_source_commit='e8687aa012aed3006ad351d5f8c2a0e8ce4b957c',
        official_file_hashes=official_hashes, model_category='specialist visual grounding MLLM; draft-and-verify REC',
        thermal_runtime_sha256=sha256(ROOT/'scripts/locus_thermal_pixels_zenith.py'), input_modality='T uint8 first channel repeated3', preprocessing='original-size lossless thermal repeat3 image passed to the official Qwen3-VL processor; LOCUS max_pixels=640*640',
        inference=dict(accept=1.0, verify=True, max_passes=8, allow_none=True, graphs=False),
        precision='BF16 Qwen3-VL backbone/autocast; native LOCUS box head',
        invalid_policy='official no-target or malformed/out-of-range box counts as miss; no GT selection',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'peft', 'huggingface-hub')},
        evaluator_sha256=sha256(Path(__file__)), annotations=ann_hashes, limit=a.limit,
        datasets=a.datasets, splits=a.splits, num_shards=a.num_shards, shard_id=a.shard_id,
        iou='float32 continuous xyxy; Acc@0.5 and Acc@0.7')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pp = a.output / 'protocol.json'
    if pp.exists():
        old = json.loads(pp.read_text())
        for k, v in protocol.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(pp, protocol)

    torch.cuda.set_device(a.device)
    model = None
    metrics_path = a.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds, split, records, total, indices in plans:
        out = a.output / ds / f'{split}_predictions.jsonl'
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(out, repair_tail=True)
        if len(rows) > len(indices):
            raise ValueError(f'Too many cached rows: {out}')
        c50 = c70 = invalid = count = 0
        iou_sum = 0.0
        for local, row in enumerate(rows):
            idx, rec = indices[local], records[indices[local]]
            gt = gt_box(rec)
            if row.get('modality')!='T':raise ValueError('Nonthermal cache')
            if row.get('index') != idx or row.get('filename') != rec[0] or row.get('caption') != str(rec[3]) or row.get('gt_xyxy') != gt:
                raise ValueError(f'Resume sample mismatch: {out}:{idx}')
            iou = box_iou_float32(row.get('pred_xyxy'), gt) if row.get('pred_xyxy') else 0.0
            if abs(iou-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
            count += 1; c50 += iou >= .5; c70 += iou >= .7
            invalid += row.get('pred_xyxy') is None; iou_sum += iou
        started = time.perf_counter()
        print(f'{ds}/{split} rank={a.shard_id}: resuming {count}/{len(indices)}', flush=True)
        with out.open('a', encoding='utf-8') as stream:
            for local in range(count, len(indices)):
                idx, rec = indices[local], records[indices[local]]
                path, pixels_sha = thermal_png(resolve_image(a.data_root,rec[0]))
                with Image.open(path) as im:
                    image = im.convert('RGB'); width, height = image.size
                if model is None:
                    print(f'Loading LOCUS-2B on {a.device}', flush=True)
                    model = from_pretrained(a.model, device=a.device, graphs=False)
                phrase = str(rec[3])
                with torch.inference_mode():
                    result = ground(model, image, [phrase], accept=1.0, verify=True, max_passes=8)[0]
                pred, error = parse_result(result, width, height)
                gt = gt_box(rec); iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(stream, dict(index=idx, filename=rec[0], caption=phrase, width=width, height=height,
                    modality='T',thermal_pixels_sha256=pixels_sha,response=result, pred_xyxy=pred, parse_error=error, gt_xyxy=gt, iou=iou))
                count += 1; c50 += iou >= .5; c70 += iou >= .7
                invalid += pred is None; iou_sum += iou
                if count % 20 == 0 or count == len(indices):
                    print(f'{ds}/{split} rank={a.shard_id} {count}/{len(indices)} Acc50={100*c50/count:.2f} Acc70={100*c70/count:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[split] = dict(n=count, shard_n=len(indices), full_split_n=total,
            complete=count == len(indices) and a.limit is None, selected_shard_complete=count == len(indices),
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(count, 1), acc70=c70/max(count, 1),
            mean_iou=iou_sum/max(count, 1), prediction_file=str(out))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
