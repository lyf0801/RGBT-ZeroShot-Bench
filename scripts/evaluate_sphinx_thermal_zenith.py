#!/usr/bin/env python3
"""SPHINX-v2-1k official thermal REC inference on all RGBTGroundBench splits."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from datasets.rgbt_grounding import split_path
from sphinx_runtime import SphinxRuntime, SOURCE_COMMIT, PROMPT
from rexseek_resume import read_rows, append_row, atomic_json
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
from sphinx_thermal_pixels_zenith import thermal_png, resolve_image
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gtbox(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'checkpoints/sphinx-v2-1k')
    p.add_argument('--data-root', type=Path, default=DATA/'image_data')
    p.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    actual = subprocess.check_output(['git', '-C', str(ROOT/'vendor/LLaMA2-Accessory'),
                                      'rev-parse', 'HEAD'], text=True).strip()
    if actual != SOURCE_COMMIT:
        raise ValueError(f'Unexpected SPHINX source: {actual}')
    plans, annotations = [], {}
    for ds in a.datasets:
        for sp in a.splits:
            path = split_path(a.split_root, ds, sp)
            records = torch.load(path, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                image = resolve_image(a.data_root, rec[0])
                if not image.is_file():
                    raise FileNotFoundError(image)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty phrase: {path}')
            plans.append((ds, sp, records, total))
            annotations[f'{ds}/{sp}'] = sha(path)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return
    integrity = json.loads((a.model/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'Alpha-VLLM/LLaMA2-Accessory' or integrity.get('revision') != '3a2dd5e1ae911312aad5be7fe61206da2167064a':
        raise ValueError('Unexpected SPHINX official checkpoint source')
    expected_hashes = {
        'consolidated.00-of-02.model.pth': '3e789ca71a6a25c253c086cba983610379c143ed1ec045e979014f12da0027d9',
        'consolidated.01-of-02.model.pth': '84b8cfbe6b1baa90ddd60f13ffd76f00b17c4e34e0c94a42a82f87b1cc3b295a',
    }
    if any(integrity.get('sha256', {}).get(k) != v for k, v in expected_hashes.items()):
        raise ValueError('SPHINX weights are not the verified official v2-1k checkpoint')
    for filename in ('config.json', 'meta.json', 'tokenizer.model',
                     'consolidated.00-of-02.model.pth', 'consolidated.01-of-02.model.pth'):
        if not (a.model/filename).is_file():
            raise FileNotFoundError(a.model/filename)
        if filename.endswith('.pth') and filename not in integrity['sha256']:
            raise ValueError(f'Unverified checkpoint: {filename}')
    manifest = dict(model='SPHINX-v2-1k', source_commit=SOURCE_COMMIT,
                    checkpoint=integrity, input_modality='T only; original uint8 first thermal channel repeated3; lossless original-size PNG',
                    evaluator_sha256=sha(Path(__file__)), thermal_helper_sha256=sha(ROOT/'scripts/sphinx_thermal_pixels_zenith.py'),
                    runtime_sha256=sha(ROOT/'scripts/sphinx_runtime.py'), rgb_evaluator_sha256=sha(ROOT/'scripts/evaluate_sphinx.py'),
                    input_size='official padded_resize 448x448; five views inside llama_ens5',
                    precision='official BF16; no quantization', prompt=PROMPT,
                    generation=dict(max_gen_len=30, temperature=0.1, top_p=0.75, seed=1),
                    coordinates='normalized xyxy on square canvas; inverse integer center padding; no clipping',
                    selection='first emitted box; no GT selection', invalid_policy='count as miss',
                    annotations=annotations, limit=a.limit, iou='float32 xyxy; >=0.5 and >=0.7')
    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        raise ValueError('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = a.output/'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in manifest.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(protocol, manifest)
    metricpath = a.output/'metrics.json'
    metrics = json.loads(metricpath.read_text()) if metricpath.exists() else {}
    runtime = None
    for ds, sp, records, total in plans:
        path = a.output/ds/f'{sp}_predictions.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached predictions: {path}')
        n = c50 = c70 = invalid = 0
        isum = 0.
        for i, row in enumerate(rows):
            rec = records[i]
            if row.get('modality') != 'T' or 'thermal_pixels_sha256' not in row:
                raise ValueError('Non-thermal cached row')
            gt = gtbox(rec)
            if (row['index'], row['filename'], row['caption'], row['gt_xyxy']) != (i, rec[0], str(rec[3]), gt):
                raise ValueError(f'Sample identity mismatch: {path}:{i}')
            iou = box_iou_float32(row['pred_xyxy'], gt) if row['pred_xyxy'] else 0.
            if abs(iou-row['iou']) > 1e-5:
                raise ValueError(f'IoU mismatch: {path}:{i}')
            n += 1
            c50 += iou >= .5
            c70 += iou >= .7
            invalid += row['pred_xyxy'] is None
            isum += iou
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        if n < len(records) and runtime is None:
            for name,digest in expected_hashes.items():
                if sha(a.model/name) != digest:
                    raise ValueError(f'Checkpoint SHA mismatch: {name}')
            runtime = SphinxRuntime(a.model, a.device)
        start = time.perf_counter()
        with path.open('a', encoding='utf-8') as f:
            for i in range(n, len(records)):
                rec = records[i]
                image, pixel_sha = thermal_png(resolve_image(a.data_root, rec[0]))
                result = runtime(image, str(rec[3]))
                gt = gtbox(rec)
                iou = box_iou_float32(result['pred_xyxy'], gt) if result['pred_xyxy'] else 0.
                append_row(f, dict(index=i, filename=rec[0], caption=str(rec[3]), gt_xyxy=gt, iou=iou, modality='T', thermal_pixels_sha256=pixel_sha, **result))
                n += 1
                c50 += iou >= .5
                c70 += iou >= .7
                invalid += result['pred_xyxy'] is None
                isum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-start:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total,
              correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n, 1),
              acc70=c70/max(n, 1), mean_iou=isum/max(n, 1), prediction_file=str(path))
        atomic_json(metricpath, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
