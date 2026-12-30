#!/usr/bin/env python3
"""Jag RGB-only zero-shot evaluation using the unmodified official predictor."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'vendor/Jag'))
from datasets.rgbt_grounding import split_path
from jag.predict import GroundingPredictor, prediction_to_result
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
CODE_REVISION = '57dcfa28b2174dc81f883ceb1f2af808b89ff249'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, obj):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def resolve_rgb_image(data_root, filename):
    path = data_root / 'rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1]))) / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def inspect_saved(path, records, indices=None):
    if indices is None:
        indices = list(range(len(records)))
    n = c50 = c70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(records):
                    raise ValueError(f'Too many records: {path}')
                rec = records[n]
                expected = dict(index=indices[n], filename=rec[0], caption=str(rec[3]),
                                input_phrase=str(rec[3]).strip(), gt_xyxy=gt_box(rec))
                if any(row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f'Annotation identity mismatch: {path}:{n}')
                pred = row['pred_xyxy']
                official = prediction_to_result(row['raw_bbox_cxcywh_normalized'],
                                                (row['width'], row['height']))
                if pred != official['bbox_xyxy']:
                    raise ValueError(f'Coordinate mapping mismatch: {path}:{n}')
                iou = box_iou_float32(pred, row['gt_xyxy'])
                if abs(iou-row['iou']) > 1e-5:
                    raise ValueError(f'IoU mismatch: {path}:{n}')
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None)
                iou_sum += iou
    return n, c50, c70, invalid, iou_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/jag')
    parser.add_argument('--data-root', type=Path, default=DATA/'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error('invalid shard id/count')
    args.output = args.output.resolve()
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    protocol_path = args.output/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if (integrity.get('repo') != 'xyzzzh/Jag' or
        integrity.get('revision') != '8db6a87d99698e69137650b91cac528c7ec4fa12'):
        raise ValueError('Unexpected checkpoint repository/revision')
    if 'model.safetensors' not in integrity['sha256']:
        raise ValueError('Checkpoint has not been SHA256 verified')
    source_hashes = {str(p.relative_to(ROOT/'vendor/Jag')):sha256(p)
                     for p in sorted((ROOT/'vendor/Jag/jag').glob('*.py'))}
    settings = dict(model='xyzzzh/Jag', checkpoint_integrity=integrity,
        official_code_revision=CODE_REVISION, official_source_sha256=source_hashes,
        rgb_only=True, target_dataset_training=False, record_limit=args.limit,
        preprocessing='official GroundingPredictor; original RGB; dynamic native Qwen3.5 processor',
        max_pixels=262144, max_length=2048,
        num_shards=args.num_shards, shard_id=args.shard_id,
        precision='official quality setting: FP32 weights, CUDA BF16 autocast', attention='sdpa',
        prompt='Locate the object described by: {expression.strip()}',
        decoding='single forward normalized cxcywh; official clipping and original-image pixel mapping',
        metric='float32 IoU >= 0.5/0.7; no GT supplied to model or box selection')
    if nonempty:
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Incompatible resume protocol: {k}')
    plans = []
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            ann_hash = sha256(ann)
            previous = old.get('annotations', {}).get(dataset, {}).get(split)
            if previous and previous != ann_hash:
                raise ValueError(f'Annotation changed: {ann}')
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            indices = list(range(args.shard_id, len(records), args.num_shards))
            records = [records[i] for i in indices]
            for rec in records:
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
                resolve_rgb_image(args.data_root, rec[0])
            final = args.output/dataset/f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both partial and final files exist: {final}')
            stats = inspect_saved(final if final.exists() else partial, records, indices)
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final file: {final}')
            plans.append(dict(dataset=dataset, split=split, records=records, indices=indices, full_n=full_n,
                              ann_hash=ann_hash, final=final, partial=partial, stats=stats))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p["records"]) for p in plans)} records', flush=True)
    if args.check_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(**settings, datasets=args.datasets, splits=args.splits,
        annotations=old.get('annotations', {}),
        versions={n:importlib.metadata.version(n) for n in
                  ('torch', 'torchvision', 'transformers', 'Pillow', 'huggingface-hub')})
    for p in plans:
        protocol['annotations'].setdefault(p['dataset'], {})[p['split']] = p['ann_hash']
    atomic_json(protocol_path, protocol)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    predictor = None
    for p in plans:
        dataset, split, records, indices = p['dataset'], p['split'], p['records'], p['indices']
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            if predictor is None:
                predictor = GroundingPredictor.from_checkpoint(
                    args.checkpoint, device=args.device, weight_dtype='fp32',
                    max_pixels=262144, max_length=2048)
                atomic_json(args.output/'model_runtime.json', dict(
                    parameter_count=sum(v.numel() for v in predictor.model.parameters()),
                    backbone_dtype=str(next(predictor.model.backbone.parameters()).dtype),
                    box_head_dtype=str(next(predictor.model.bbox_head.parameters()).dtype),
                    processor_size=vars(predictor.processor.image_processor.size)))
                def save_probe(module, positional, keyword):
                    atomic_json(args.output/'first_input_geometry.json', dict(
                        input_ids_shape=list(keyword['input_ids'].shape),
                        image_grid_thw=keyword['image_grid_thw'].detach().cpu().tolist(),
                        pixel_values_shape=list(keyword['pixel_values'].shape),
                        patch_size=predictor.processor.image_processor.patch_size))
                    probe.remove()
                probe = predictor.model.register_forward_pre_hook(save_probe, with_kwargs=True)
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image = resolve_rgb_image(args.data_root, rec[0])
                    result = predictor.predict(image, str(rec[3]))
                    width, height = result['image_size']
                    pred, gt = result['bbox_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt)
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    stream.write(json.dumps(dict(index=indices[index], filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]).strip(), width=width, height=height,
                        pred_xyxy=pred, gt_xyxy=gt, iou=iou, **result), ensure_ascii=False)+'\n')
                    stream.flush()
                    if n % 20 == 0 or n == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            p['partial'].replace(p['final'])
        prior = metrics.get(dataset, {}).get(split, {})
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=p['full_n'], correct50=c50,
            correct70=c70, invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1), seconds=prior.get('seconds',0)+time.perf_counter()-started,
            seconds_excludes_prior_partial=bool(saved and not prior), resumed_records=saved,
            annotation_sha256=p['ann_hash'], prediction_file=str(p['final']))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
