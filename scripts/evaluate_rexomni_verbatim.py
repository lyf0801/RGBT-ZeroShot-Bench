#!/usr/bin/env python3
"""Rex-Omni RGB/T native detection, original expression without project lower()."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor')]
import numpy as np
from PIL import Image
import torch
from datasets.rgbt_grounding import split_path
from realvlgr1_thermal_pixels import thermal_image
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
TASK = 'Detect {expression}. Output the bounding box coordinates in [x0, y0, x1, y1] format.'
GENERATION = dict(max_tokens=512, temperature=0, top_p=1., top_k=0, repetition_penalty=1.05)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def resolve_image(root, name, modality):
    path = root / 'rgbtvg/rgbtvg-images/all' / ('rgb' if modality == 'rgb' else 'ir') / name
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)

def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]

def select_first(boxes, width, height):
    if not boxes:
        return None, 'no_native_box'
    values = list(map(float, boxes[0]))
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return None, 'invalid_first_native_box'
    box = [max(0., min(float(width if i % 2 == 0 else height), value)) for i, value in enumerate(values)]
    if box[0] >= box[2] or box[1] >= box[3]:
        return None, 'degenerate_first_native_box'
    return box, None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
    parser.add_argument('--modality', choices=('rgb', 't'), required=True)
    parser.add_argument('--model-id', type=Path, default=ROOT / 'checkpoints/rex-omni')
    parser.add_argument('--data-root', type=Path, default=data / 'image_data')
    parser.add_argument('--split-root', type=Path, default=data / 'ref_data_shuffled')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--sample-indices', type=int, nargs='+', help='Diagnostic only; saves original indices.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.limit is not None and args.sample_indices is not None:
        parser.error('Use only --limit or --sample-indices')
    if args.sample_indices is not None and (len(set(args.sample_indices)) != len(args.sample_indices) or any(i < 0 for i in args.sample_indices)):
        parser.error('Sample indices must be distinct and nonnegative')
    wrong_root = ROOT / ('runs/custom_official_t' if args.modality == 'rgb' else 'runs/custom_official_rgb')
    if args.output.resolve().is_relative_to(wrong_root.resolve()):
        parser.error('Output conflicts with the other modality')
    integrity = json.loads((args.model_id / 'integrity_verified.json').read_text())
    for name, expected in integrity['sha256'].items():
        if sha(args.model_id / name) != expected:
            raise ValueError(f'Checkpoint integrity mismatch: {name}')
    plans, annotation_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            indices = list(range(len(records)))
            if args.limit is not None:
                indices = indices[:args.limit]
            if args.sample_indices is not None:
                indices = list(args.sample_indices)
                if any(i >= len(records) for i in indices):
                    raise ValueError(f'Diagnostic index out of range for {dataset}/{split}')
            for index in indices:
                record = records[index]
                resolve_image(args.data_root, record[0], args.modality)
                if not isinstance(record[3], str) or not record[3].strip():
                    raise ValueError(f'Invalid expression: {dataset}/{split}/{index}')
            annotation_hashes[f'{dataset}/{split}'] = sha(annotation)
            plans.append((dataset, split, records, indices))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p[3]) for p in plans)} records; original expression case/newlines preserved', flush=True)
    if args.check_only:
        return
    source_files = [Path(__file__), ROOT / 'scripts/realvlgr1_thermal_pixels.py', ROOT / 'scripts/rexseek_resume.py', ROOT / 'scripts/verify_mllm_zero_shot.py']
    source_files += sorted((ROOT / 'vendor/rex_omni').glob('*.py'))
    protocol = dict(model='IDEA-Research/Rex-Omni', weight_provenance=integrity,
        source_provenance=json.loads((ROOT / 'vendor/rex_omni/PROVENANCE.json').read_text()),
        input_modality=args.modality.upper(), input_expression='verbatim original annotation; no lower, strip, punctuation or whitespace rewrite',
        task=TASK, native_api='RexOmniWrapper.inference(images=[image], task=detection, categories=[[original_expression]])',
        system='You are a helpful assistant', preprocessing='original-size RGB PIL or stored uint8 thermal first channel repeated3; native author smart_resize/processor defaults; no GroundBench resize/padding',
        min_pixels=16 * 28 * 28, max_pixels=2560 * 28 * 28,
        selection='first native parsed box only; clamp to original dimensions; invalid first counts as miss; no fallback or GT selection',
        coordinate_units='native parser bins0..999 mapped by /999 to original image dimensions',
        generation=GENERATION, precision='BF16; SDPA; unquantized; same historical evaluator generation settings',
        batch_size=1, seed=2026, metric='float32 continuous xyxy IoU>=0.5/0.7',
        sources={str(p.relative_to(ROOT)):sha(p) for p in source_files},
        checkpoint_assets={p.name:sha(p) for p in sorted(args.model_id.glob('*.json'))},
        versions={name:importlib.metadata.version(name) for name in ('torch','transformers','qwen-vl-utils','Pillow')},
        annotations=annotation_hashes, datasets=args.datasets, splits=args.splits, limit=args.limit,
        sample_indices=args.sample_indices)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.seek(0); lock.truncate(); lock.write(json.dumps(dict(pid=os.getpid(),host=socket.gethostname()))); lock.flush()
    pp = args.output / 'protocol.json'
    if pp.exists() and json.loads(pp.read_text()) != protocol:
        raise ValueError('Protocol mismatch; do not mix old lowercased predictions with verbatim results')
    if not pp.exists():
        atomic_json(pp, protocol)
    from rex_omni import RexOmniWrapper
    from rex_omni.parser import parse_prediction
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    model, captured, metrics = None, [], {}
    for dataset, split, records, indices in plans:
        path = args.output / dataset / f'{split}_predictions.jsonl'
        path.parent.mkdir(exist_ok=True)
        saved = read_rows(path, repair_tail=True)
        if len(saved) > len(indices):
            raise ValueError(f'Too many cached rows: {path}')
        n = correct50 = correct70 = invalid = multi = 0
        iou_sum = 0.
        for position, row in enumerate(saved):
            index = indices[position]; record = records[index]
            expected = dict(index=index,filename=record[0],caption=record[3],gt_xyxy=gt_box(record),input_modality=args.modality.upper(),prompt=TASK.format(expression=record[3]))
            if any(row.get(k) != value for k, value in expected.items()):
                raise ValueError(f'Resume identity mismatch: {path}:{position}')
            parsed = parse_prediction(row['raw_answer'], row['width'], row['height'], 'detection')
            boxes = [item['coords'] for entries in parsed.values() for item in entries if item['type'] == 'box']
            pred, error = select_first(boxes, row['width'], row['height'])
            iou = box_iou_float32(pred, row['gt_xyxy']) if pred else 0.
            if boxes != row['all_canvas_boxes'] or pred != row['pred_xyxy'] or error != row['parse_error'] or abs(iou - row['iou']) > 1e-6:
                raise ValueError(f'Cached output/score mismatch: {path}:{position}')
            n += 1; correct50 += int(iou >= .5); correct70 += int(iou >= .7); invalid += int(pred is None); multi += int(len(boxes) > 1); iou_sum += iou
        print(f'{dataset}/{split}: resuming {n}/{len(indices)}', flush=True)
        start = time.perf_counter()
        if n < len(indices) and model is None:
            model = RexOmniWrapper(str(args.model_id), backend='transformers', **GENERATION,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda:0')
            model.model.eval().requires_grad_(False)
            native_call = model.processor.__class__.__call__
            def capture(processor, *a, **kw):
                result = native_call(processor, *a, **kw)
                values = result['pixel_values'].detach().cpu().contiguous()
                captured.append(dict(pixel_shape=list(values.shape), pixel_dtype=str(values.dtype),
                    pixel_sha256=hashlib.sha256(values.view(torch.uint8).numpy().tobytes()).hexdigest(),
                    image_grid_thw=result['image_grid_thw'].tolist(),
                    input_ids_sha256=hashlib.sha256(result['input_ids'].cpu().contiguous().numpy().tobytes()).hexdigest(),
                    serialized_chat=kw.get('text')))
                return result
            model.processor.__class__.__call__ = capture
        with path.open('a', encoding='utf-8') as stream:
            for position in range(n, len(indices)):
                index = indices[position]; record = records[index]
                image_path = resolve_image(args.data_root, record[0], args.modality)
                if args.modality == 't':
                    image, pixels_sha = thermal_image(image_path)
                else:
                    with Image.open(image_path) as source:
                        image = source.convert('RGB')
                    pixels_sha = hashlib.sha256(np.ascontiguousarray(np.asarray(image)).tobytes()).hexdigest()
                width, height = image.size
                captured.clear()
                with torch.inference_mode():
                    result = model.inference(images=[image], task='detection', categories=[[record[3]]])[0]
                if result['prompt'] != TASK.format(expression=record[3]):
                    raise ValueError('Native task did not preserve exact original expression')
                boxes = [item['coords'] for entries in result['extracted_predictions'].values() for item in entries if item['type'] == 'box']
                pred, error = select_first(boxes, width, height)
                gt = gt_box(record)
                iou = box_iou_float32(pred, gt) if pred else 0.
                row = dict(index=index,filename=record[0],caption=record[3],input_modality=args.modality.upper(),
                    image_path=str(image_path),image_file_sha256=sha(image_path),image_pixels_sha256=pixels_sha,
                    thermal_pixels_sha256=pixels_sha if args.modality=='t' else None,
                    width=width,height=height,prompt=result['prompt'],raw_answer=result['raw_output'],
                    pred_xyxy=pred,parse_error=error,gt_xyxy=gt,iou=iou,all_canvas_boxes=boxes,
                    resized_size=result['resized_size'],processor=captured[-1] if captured else None,
                    inference_time=result.get('inference_time'),num_prompt_tokens=result.get('num_prompt_tokens'),num_output_tokens=result.get('num_output_tokens'))
                append_row(stream, row)
                n += 1; correct50 += int(iou >= .5); correct70 += int(iou >= .7); invalid += int(pred is None); multi += int(len(boxes)>1); iou_sum += iou
                if n % 20 == 0 or n == len(indices):
                    print(f'{dataset}/{split} {n}/{len(indices)} Acc50={100*correct50/n:.2f} Acc70={100*correct70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(dataset,{})[split] = dict(n=n,full_split_n=len(records),complete=n==len(records) and indices==list(range(len(records))),
            correct50=correct50,correct70=correct70,invalid=invalid,multi_box=multi,acc50=correct50/max(n,1),acc70=correct70/max(n,1),mean_iou=iou_sum/max(n,1),prediction_file=str(path))
        atomic_json(args.output / 'metrics.json', metrics)
    print('Completed native verbatim evaluation; no project expression.lower().',flush=True)

if __name__ == '__main__':
    main()
