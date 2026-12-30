#!/usr/bin/env python3
"""Official LLMDet REC selection, adapted to HF official Swin-L weights."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from llmdet_thermal_runtime_zenith import Runtime, ROOT, OFFICIAL_COMMIT, SOURCE_SHA

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def resolve_image(data_root, filename):
    path = data_root/'image_data/rgbtvg/rgbtvg-images/all/ir'/filename
    if path.is_file():
        return path
    # Absolute image links can become stale after relocation.
    # Resolve read-only; never rewrite shared dataset links.
    if path.is_symlink():
        old = os.readlink(path)
        prefix = '../../'
        if old.startswith(prefix):
            relocated = ROOT.parents[1]/old[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def summarize(rows):
    n = len(rows)
    c50 = sum(r['iou'] >= .5 for r in rows)
    c70 = sum(r['iou'] >= .7 for r in rows)
    return dict(n=n, correct50=c50, correct70=c70, acc50=c50/max(n, 1),
                acc70=c70/max(n, 1), invalid=sum(r['pred_xyxy'] is None for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT/'checkpoints/llmdet_large')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT.parent/'dataset_and_pretrain_model/datasets/VG')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--log-interval', type=int, default=20)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.log_interval < 1:
        parser.error('--log-interval must be positive')
    weight_sha = digest(args.model/'model.safetensors')
    if weight_sha != '6799bea5a4fe67ddda9ba55cf46cff06ae82653f3415e2d7d08428e02f3a0766':
        raise RuntimeError(f'Official LLMDet-L weight mismatch: {weight_sha}')
    files = [Path(__file__).resolve(), ROOT/'scripts/llmdet_rec_runtime.py', ROOT/'scripts/llmdet_thermal_runtime_zenith.py',
             args.model/'config.json', args.model/'preprocessor_config.json',
             args.model/'tokenizer_config.json', args.model/'tokenizer.json',
             args.model/'vocab.txt', ROOT/'scripts/llmdet_thermal_bootstrap_zenith.py']
    source_hashes = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p)
                     for p in files if p.is_file()}
    manifest = dict(protocol='llmdet_hf_author_rec_thermal_v1', method='LLMDet-L (author REC selection; HF forward)',
                    official_commit=OFFICIAL_COMMIT, official_detector_source_sha256=SOURCE_SHA,
                    model_sha256=weight_sha, files_sha256=source_hashes,
                    input='original uint8 thermal first channel repeated3; lossless PNG; author Pillow FixScaleResize800/1333; official checkpoint normalization',
                    prediction='author NLTK subject-token mean; top30; clamp; author spatial rerank; top1',
                    checkpoint_difference='Swin-L HF; paper other benchmarks use Swin-T only p5',
                    forward_parity='HF conversion; MMDetection numerical equivalence not asserted',
                    precision='float32', nltk_version='3.8.1', max_text_tokens=256,
                    datasets=args.datasets, splits=args.splits, limit=args.limit)
    output = args.output.resolve()
    if output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):parser.error('RGB output protected')
    output.mkdir(parents=True, exist_ok=True)
    mp = output/'protocol.json'
    if mp.exists():
        old = json.loads(mp.read_text())
        if old != manifest:
            keys = [k for k in set(old)|set(manifest) if old.get(k) != manifest.get(k)]
            raise ValueError(f'Protocol mismatch {keys}; never mix legacy detection outputs with REC outputs')
    else:
        if list(output.rglob('*predictions.jsonl*')):
            raise ValueError('Existing predictions without REC protocol; refuse to adopt')
        atomic_json(mp, manifest)
    plans = []
    for dataset in args.datasets:
        for split in args.splits:
            records = torch.load(split_path(args.data_root/'ref_data_shuffled', dataset, split),
                                 map_location='cpu', weights_only=False)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for index, record in enumerate(records):
                resolve_image(args.data_root, str(record[0]))
                x, y, w, h = map(float, record[2])
                expected.append(dict(index=index, filename=str(record[0]), caption=str(record[3]),
                                     gt_xyxy=[x, y, x+w, y+h]))
            path = output/dataset/f'{split}_predictions.jsonl'
            tmp = path.with_suffix('.jsonl.tmp')
            saved = path if path.exists() else tmp
            rows = read_rows(saved, repair_tail=saved == tmp)
            validate_prefix(rows, expected, ('index', 'filename', 'caption', 'gt_xyxy'), saved)
            if any(r.get('modality')!='T' or 'thermal_pixels_sha256' not in r or 'candidate_query_ids' not in r or 'subject_token_map' not in r for r in rows):
                raise ValueError(f'Non-REC rows in {saved}')
            for row in rows:
                iou=box_iou_float32(row['pred_xyxy'],row['gt_xyxy'])
                if abs(iou-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
            plans.append((dataset, split, records, expected, path, tmp, rows))
    print(f'REC preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records; saved={sum(len(x[-1]) for x in plans)}', flush=True)
    if args.check_only:
        return
    pending = any(len(x[-1]) != len(x[2]) for x in plans)
    runtime = Runtime(args.model, args.device) if pending else None
    metrics = {}
    for dataset, split, records, expected, path, tmp, rows in plans:
        start = len(rows)
        if start == len(records):
            metrics.setdefault(dataset, {})[split] = summarize(rows)
            continue
        print(f'{dataset}/{split}: resuming {start}/{len(records)}', flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with tmp.open('a', encoding='utf8') as stream:
            for index in range(start, len(records)):
                record = records[index]
                result = runtime(resolve_image(args.data_root, str(record[0])), str(record[3]))
                iou = box_iou_float32(result['pred_xyxy'], expected[index]['gt_xyxy'])
                row = dict(expected[index], **result, iou=iou)
                append_row(stream, row)
                rows.append(row)
                if (index+1) % args.log_interval == 0 or index+1 == len(records):
                    status = summarize(rows)
                    print(f'{dataset}/{split} {index+1}/{len(records)} Acc50={100*status["acc50"]:.2f} Acc70={100*status["acc70"]:.2f} invalid={status["invalid"]} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        tmp.replace(path)
        metrics.setdefault(dataset, {})[split] = summarize(rows)
        atomic_json(output/'metrics.json', metrics)
    atomic_json(output/'metrics.json', metrics)
    print(f'Completed author REC selection: {output}', flush=True)


if __name__ == '__main__':
    main()
