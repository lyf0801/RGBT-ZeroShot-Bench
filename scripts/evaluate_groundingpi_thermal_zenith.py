#!/usr/bin/env python3
"""RGB-only zero-shot GroundingPI REC; official reference server and client parser."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import tempfile
import numpy as np
from rexseek_resume import read_rows
from datetime import datetime, timezone

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from groundingpi_protocol import prepare_phrase, infer_one, pixel_box, build_refer_bbox_prompt
from verify_mllm_zero_shot import box_iou_float32

HOME=ROOT.parents[1]
DATA = HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def thermal_path(root,name):
    p=root/'rgbtvg/rgbtvg-images/all/ir'/name
    if p.is_file():return p
    if p.is_symlink():
        v=os.readlink(p)
        if v.startswith('../../'):
            moved=HOME/v[len('../../'):]
            if moved.is_file():return moved
    raise FileNotFoundError(p)
def thermal_pixels(path):
    with Image.open(path) as im:a=np.asarray(im);mode=im.mode
    if mode not in ('L','RGB','RGBA'):raise ValueError(mode)
    if a.ndim==3:a=a[...,0]
    if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('Expected uint8 thermal channel')
    return np.ascontiguousarray(np.repeat(a[...,None],3,axis=2)),mode


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def atomic_json(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def inspect_saved(path, records):
    if path.exists():
        for r in read_rows(path,repair_tail=True):
            if r.get('modality')!='T':raise ValueError('Non-thermal prediction')
    n = c50 = c70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(records):
                    raise ValueError(f'Too many predictions: {path}')
                rec = records[n]
                expected = dict(index=n, filename=rec[0], caption=str(rec[3]),
                                input_phrase=prepare_phrase(str(rec[3])), gt_xyxy=gt_box(rec))
                if any(row.get(key) != value for key, value in expected.items()):
                    raise ValueError(f'Saved prediction differs from annotation: {path}, index={n}')
                box = row['pred_xyxy']
                if box != pixel_box(row['normalized_box'], row['width'], row['height']):
                    raise ValueError(f'Saved coordinate mapping differs: {path}, index={n}')
                iou = box_iou_float32(box, row['gt_xyxy']) if box is not None else 0.0
                if abs(iou - row['iou']) > 1e-5:
                    raise ValueError(f'Saved IoU differs: {path}, index={n}')
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(box is None); iou_sum += iou
    return n, c50, c70, invalid, iou_sum


def preflight(args, old):
    plans, changes = [], []
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            ann_hash = sha256(ann)
            previous_hash = old.get('annotations', {}).get(dataset, {}).get(split)
            if previous_hash and previous_hash != ann_hash:
                raise ValueError(f'Annotation changed: {ann}')
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for index, rec in enumerate(records):
                thermal_path(args.data_root,rec[0])
                raw = str(rec[3])
                cleaned = prepare_phrase(raw)
                build_refer_bbox_prompt(cleaned)  # validate all descriptions before GPU load
                if raw != cleaned:
                    changes.append(dict(dataset=dataset, split=split, index=index,
                                        caption=raw, input_phrase=cleaned))
            final = args.output / dataset / f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both final and partial files exist: {final}')
            source = final if final.exists() else partial
            stats = inspect_saved(source, records)
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Final file has incomplete record count: {final}')
            plans.append(dict(dataset=dataset, split=split, ann=ann, sha256=ann_hash,
                              records=records, full_n=full_n, final=final, partial=partial, stats=stats))
    return plans, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8132/v1')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/groundingpi')
    parser.add_argument('--data-root', type=Path, default=DATA/'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 8192 or args.timeout <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error('Invalid token/timeout/record limit')
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):parser.error('RGB outputs protected')
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output already exists: {args.output}; use --resume')
    old_path = args.output/'protocol.json'
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    expected = set(json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(integrity['sha256']):
        raise ValueError('Checkpoint verification is incomplete')
    settings = dict(model='GroundingPI/GroundingPI', checkpoint_integrity=integrity,
                    rgb_only=False, modality="T", evaluator_sha256=sha256(__file__), rgb_protocol_sha256=sha256(ROOT/"scripts/groundingpi_protocol.py"), target_dataset_training=False, record_limit=args.limit,
                    max_tokens=args.max_tokens, backend='official native Transformers reference service',
                    precision='bfloat16', attention='sdpa', image_max_token_num=512,
                    parsing='official grounding_pi.client.parse_response; first returned box; no GT selection',
                    coordinate_remap='official client: 0..999 -> original width-1 and height-1',
                    phrase_preprocessing='Cc whitespace runs -> ASCII space, then official NFC/trim/validation',
                    official_code_revision='090932430bbbeea004cfa461767ede7f563c0f3a')
    if nonempty:
        for key, value in settings.items():
            if old.get(key) != value:
                raise ValueError(f'Incompatible resume protocol: {key}')
    plans, changes = preflight(args, old)
    print(f'Preflight passed: {len(plans)} splits; {len(changes)} normalized descriptions; '
          f'{sum(p["stats"][0] for p in plans)} saved predictions reusable', flush=True)
    if args.check_only:
        return
    for name,expected_sha in integrity['sha256'].items():
        if sha256(args.checkpoint/name)!=expected_sha:raise ValueError('Checkpoint SHA mismatch: '+name)
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if old:
        (args.output/f'protocol.before_resume.{stamp}.json').write_bytes(old_path.read_bytes())
    protocol = dict(**settings, datasets=args.datasets, splits=args.splits,
                    preprocessing='Original uint8 thermal first channel repeated3 -> lossless PNG -> checkpoint native processor; official IMAGE_MAX_TOKEN_NUM=512',
                    generation=dict(temperature=0, top_p=1, top_k=0, repetition_penalty=1,
                                    non_thinking=True, max_tokens=args.max_tokens),
                    metric='Acc@0.5/0.7, float32 IoU >= threshold; invalid/missing prediction is a miss',
                    annotations=old.get('annotations', {}),
                    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers')})
    for p in plans:
        protocol['annotations'].setdefault(p['dataset'], {})[p['split']] = p['sha256']
    atomic_json(old_path, protocol)
    atomic_json(args.output/'phrase_preflight.json', dict(changes=changes))
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for p in plans:
        dataset, split, records = p['dataset'], p['split'], p['records']
        if p['final'].exists():
            print(f'Skip completed {dataset}/{split}', flush=True)
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting at {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image = thermal_path(args.data_root,rec[0])
                    pixels,storage_mode=thermal_pixels(image)
                    pixel_sha=hashlib.sha256(pixels.tobytes()).hexdigest()
                    with Image.open(image) as source:
                        width, height = source.size
                    phrase = prepare_phrase(str(rec[3]))
                    with tempfile.TemporaryDirectory(prefix='pi_t_',dir=os.environ.get('TMPDIR')) as temp:
                        png=Path(temp)/'thermal.png';Image.fromarray(pixels).save(png)
                        result = infer_one(args.base_url, png, phrase, args.max_tokens, args.timeout)
                    pred = pixel_box(result['normalized_box'], width, height)
                    gt = gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                    invalid += int(pred is None); iou_sum += iou
                    stream.write(json.dumps(dict(index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=phrase, width=width, height=height, pred_xyxy=pred, modality="T", thermal_pixels_sha256=pixel_sha, thermal_storage_mode=storage_mode,
                        gt_xyxy=gt, iou=iou, **result), ensure_ascii=False)+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                    if n % 20 == 0 or n == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            p['partial'].replace(p['final'])
        previous = metrics.get(dataset, {}).get(split, {})
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=p['full_n'], correct50=c50,
            correct70=c70, invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1), seconds=previous.get('seconds',0)+time.perf_counter()-started,
            seconds_excludes_prior_partial=bool(saved and not previous), resumed_records=saved,
            annotation_sha256=p['sha256'], prediction_file=str(p['final']))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
