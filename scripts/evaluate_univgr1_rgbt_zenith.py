#!/usr/bin/env python3
"""UniVG-R1 RGB-T evaluation with frozen native Qwen2-VL visual-token addition."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from datasets.rgbt_grounding import split_path
from realvlgr1_thermal_pixels import resolve_image as resolve_thermal
from rexseek_resume import append_row, atomic_json, read_rows
from univgr1_protocol import build_prompt, parse_response
from univgr1_thermal_pixels_zenith import thermal_png
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
CHECKPOINT = ROOT / 'checkpoints/univg-r1'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = '8c137311d12e55ea1796df38a2d285a706b8d5ab'
CODE_REVISION = '44868ea30073c104d026186418291757454ae9d7'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_rgb(data_root, filename):
    path = data_root / 'rgbtvg/rgbtvg-images/all/rgb' / filename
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
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def verify_checkpoint():
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text())
    if (integrity.get('repo'), integrity.get('revision')) != ('GD-ML/UniVG-R1', MODEL_REVISION):
        raise ValueError('Checkpoint identity/revision differs from official UniVG-R1')
    weight_map = json.loads((CHECKPOINT / 'model.safetensors.index.json').read_text())['weight_map']
    weights = sorted(set(weight_map.values()))
    for name in weights:
        expected = integrity.get('sha256', {}).get(name)
        if not expected or sha256(CHECKPOINT / name) != expected:
            raise ValueError(f'Official checkpoint SHA256 mismatch: {name}')
    tokenizer = integrity.get('sha256', {}).get('tokenizer.json')
    if not tokenizer or sha256(CHECKPOINT / 'tokenizer.json') != tokenizer:
        raise ValueError('Official tokenizer SHA256 mismatch')
    return integrity


def make_plans(args):
    plans, annotations, unique = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            annotation_hash = sha256(annotation)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_count = len(records)
            selected = records[:args.limit] if args.limit else records
            for index, record in enumerate(selected):
                if len(record) < 4 or not str(record[3]).strip():
                    raise ValueError(f'Invalid expression: {annotation}:{index}')
                filename = str(record[0])
                if filename not in unique:
                    rgb = resolve_rgb(args.data_root, filename)
                    thermal = resolve_thermal(args.data_root, filename)
                    with Image.open(rgb) as image:
                        rgb_size = image.size
                    with Image.open(thermal) as image:
                        thermal_size = image.size
                        thermal_mode = image.mode
                    if rgb_size != thermal_size:
                        raise ValueError(f'RGB/T original image dimensions differ: {filename}: {rgb_size} vs {thermal_size}')
                    if thermal_mode not in ('L', 'RGB', 'RGBA'):
                        raise ValueError(f'Unsupported thermal image mode {thermal_mode}: {filename}')
                    unique[filename] = (rgb, thermal, rgb_size, thermal_mode)
            annotations[f'{dataset}/{split}'] = annotation_hash
            plans.append(dict(dataset=dataset, split=split, records=selected,
                              full_count=full_count, annotation=annotation,
                              annotation_hash=annotation_hash))
    return plans, annotations, unique


def verify_saved(path, records, data_root, dataset, split):
    rows = read_rows(path, repair_tail=True) if path.exists() else []
    if len(rows) > len(records):
        raise ValueError(f'Too many saved rows: {path}')
    for index, (row, record) in enumerate(zip(rows, records)):
        rgb_path = resolve_rgb(data_root, str(record[0]))
        thermal_path = resolve_thermal(data_root, str(record[0]))
        _, thermal_digest = thermal_png(thermal_path)
        expected = dict(dataset=dataset, split=split, index=index,
                        filename=str(record[0]), caption=str(record[3]),
                        input_phrase=str(record[3]), gt_xyxy=gt_box(record),
                        input_modality='RGB+T', task_prompt=build_prompt(str(record[3])),
                        thermal_pixels_sha256=thermal_digest)
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Saved identity mismatch: {path}:{index}')
        parsed = parse_response(row.get('response', ''), row['width'], row['height'])
        if any(row.get(key) != value for key, value in parsed.items()):
            raise ValueError(f'Saved coordinate parse differs: {path}:{index}')
        pred = parsed['pred_xyxy']
        iou = float(box_iou_float32(pred, row['gt_xyxy'])) if pred is not None else 0.0
        if not math.isfinite(float(row.get('iou', float('nan')))) or abs(iou - row['iou']) > 1e-6:
            raise ValueError(f'Saved IoU differs: {path}:{index}')
        if row.get('fusion') != 'A+B' or not row.get('fusion_audit', {}).get('actual_decoder_inputs_exact'):
            raise ValueError(f'Missing fused decoder evidence: {path}:{index}')
        with Image.open(rgb_path) as image:
            rgb_digest = hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()
        if row.get('rgb_pixels_sha256') != rgb_digest:
            raise ValueError(f'Saved RGB source differs: {path}:{index}')
    return rows


def summarize(rows, full_count):
    count = len(rows)
    ious = [float(row['iou']) for row in rows]
    return dict(n=count, full_split_n=full_count,
                correct50=sum(value >= .5 for value in ious),
                correct70=sum(value >= .7 for value in ious),
                invalid=sum(row['pred_xyxy'] is None for row in rows),
                acc50=sum(value >= .5 for value in ious) / max(count, 1),
                acc70=sum(value >= .7 for value in ious) / max(count, 1),
                mean_iou=sum(ious) / max(count, 1), complete=count == full_count)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if args.checkpoint.resolve() != CHECKPOINT.resolve():
        raise ValueError('This adapter is pinned to the locally verified UniVG-R1 checkpoint')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.output.name == 'full' and args.limit is not None:
        parser.error('A limited smoke cannot write to the production full directory')
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT / 'runs/custom_official_rgb').resolve()) or args.output.is_relative_to((ROOT / 'runs/custom_official_t').resolve()):
        raise ValueError('RGB-T predictions cannot be written under a single-modal output directory')
    if args.output.exists() and any(args.output.iterdir()) and not (args.output / 'protocol.json').exists():
        raise ValueError(f'Nonempty output has no protocol: {args.output}')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError(f'Output already has records; pass --resume to continue: {args.output}')

    integrity = verify_checkpoint()
    plans, annotations, unique = make_plans(args)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p["records"]) for p in plans)} expressions, '
          f'{len(unique)} paired images', flush=True)
    if args.check_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from univgr1_rgbt_runtime_zenith import Runtime
    from qwen_vl_utils import process_vision_info
    import transformers

    source_files = ('scripts/evaluate_univgr1_rgbt_zenith.py',
                    'scripts/univgr1_rgbt_runtime_zenith.py',
                    'scripts/univgr1_protocol.py',
                    'scripts/univgr1_thermal_pixels_zenith.py',
                    'scripts/realvlgr1_thermal_pixels.py',
                    'scripts/custom_tasks/univgr1_rgbt_zenith.sh',
                    'scripts/custom_tasks/common.sh',
                    'datasets/rgbt_grounding.py')
    protocol = dict(
        model='GD-ML/UniVG-R1', model_revision=MODEL_REVISION,
        official_zero_shot_code_revision=CODE_REVISION,
        official_source_sha256=sha256(ROOT / 'vendor/UniVG-R1/eval/zero_shot/lisa_evaluation/eval.py'),
        checkpoint_integrity=integrity,
        source_sha256={name: sha256(ROOT / name) for name in source_files},
        processor_files={name: sha256(args.checkpoint / name) for name in
                         ('config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                          'added_tokens.json', 'generation_config.json', 'chat_template.json')},
        runtime_versions={name: importlib.metadata.version(name) for name in
                          ('torch', 'transformers', 'qwen-vl-utils', 'flash-attn', 'Pillow')},
        input_modality='RGB+T', thermal_policy='stored uint8 thermal channel 0 repeated to RGB; original paired geometry',
        visual_fusion='same frozen native Qwen2-VL visual tower and merger independently encode RGB/T; raw elementwise A+B after merger, before original image-token scatter',
        author_prompt=build_prompt('{expression}'), prompt_provenance='UniVG-R1 official zero-shot LISA prompt',
        coordinate_system='first official integer box in 0-1000 normalized original-image coordinates',
        generation=dict(max_new_tokens=256, other_parameters='checkpoint generation_config unchanged', seed=1234),
        precision='BF16, unquantized, flash_attention_2; official AutoProcessor max_pixels=640000 and process_vision_info',
        metrics='original integer xywh GT; float32 continuous IoU thresholds 0.5/0.7; invalid boxes are misses',
        datasets=args.datasets, splits=args.splits, record_limit=args.limit,
        annotations=annotations, data_root=str(args.data_root.resolve()),
        scope='benchmark RGB-T adaptation with frozen weights; not author-native RGB-T')
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if previous != protocol:
            fields = sorted(key for key in set(previous) | set(protocol)
                            if previous.get(key) != protocol.get(key))
            raise ValueError('Protocol mismatch: ' + ', '.join(fields))
    elif any(args.output.rglob('*_predictions.jsonl')):
        raise ValueError('Prediction files exist without a protocol')
    else:
        atomic_json(protocol_path, protocol)

    summaries = {}
    runtime = None
    started = time.perf_counter()
    for plan in plans:
        dataset, split, records = plan['dataset'], plan['split'], plan['records']
        final = args.output / dataset / f'{split}_predictions.jsonl'
        partial = final.with_suffix('.jsonl.tmp')
        if final.exists() and partial.exists():
            raise ValueError(f'Both partial and final predictions exist: {final}')
        path = final if final.exists() else partial
        rows = verify_saved(path, records, args.data_root, dataset, split)
        if final.exists() and len(rows) != len(records):
            raise ValueError(f'Incomplete final prediction file: {final}')
        print(f'{dataset}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
        if len(rows) < len(records):
            if runtime is None:
                torch.manual_seed(1234)
                runtime = Runtime(args.device)
                atomic_json(args.output / 'model_runtime.json', dict(
                    parameter_count=sum(p.numel() for p in runtime.model.parameters()),
                    trainable_parameters=sum(p.numel() for p in runtime.model.parameters() if p.requires_grad),
                    weight_dtype=str(next(runtime.model.parameters()).dtype),
                    attention=runtime.model.config._attn_implementation,
                    generation_config=runtime.model.generation_config.to_dict(),
                    loading=json.loads(json.dumps(runtime.loading, default=list)),
                    device=args.device, single_process=True))
                print('UniVG-R1 RGB-T loaded: frozen native Qwen2-VL vision+merger A+B; '
                      'official LISA prompt/decoder retained; one GPU', flush=True)
            final.parent.mkdir(parents=True, exist_ok=True)
            with partial.open('a', encoding='utf-8') as stream:
                for index in range(len(rows), len(records)):
                    record = records[index]
                    filename, expression = str(record[0]), str(record[3])
                    rgb_path, thermal_path, (width, height), thermal_mode = unique[filename]
                    thermal_image_path, thermal_digest = thermal_png(thermal_path)
                    with Image.open(thermal_image_path) as image:
                        thermal_array = np.asarray(image.convert('RGB')).copy()
                    result = runtime(rgb_path, thermal_array, expression)
                    if (result['width'], result['height']) != (width, height):
                        raise ValueError('Model result geometry differs from paired original images')
                    pred = result['pred_xyxy']
                    ground_truth = gt_box(record)
                    iou = float(box_iou_float32(pred, ground_truth)) if pred is not None else 0.0
                    with Image.open(rgb_path) as image:
                        rgb_digest = hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()
                    row = dict(dataset=dataset, split=split, index=index, filename=filename,
                               caption=expression, gt_xyxy=ground_truth,
                               input_modality='RGB+T', rgb_pixels_sha256=rgb_digest,
                               thermal_pixels_sha256=thermal_digest, thermal_mode=thermal_mode,
                               iou=iou, **result)
                    append_row(stream, row)
                    rows.append(row)
                    if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(records):
                        print(f'{dataset}/{split} {len(rows)}/{len(records)} '
                              f'Acc50={100*sum(float(r["iou"]) >= .5 for r in rows)/len(rows):.2f} '
                              f'Acc70={100*sum(float(r["iou"]) >= .7 for r in rows)/len(rows):.2f} '
                              f'invalid={sum(r["pred_xyxy"] is None for r in rows)} '
                              f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
            partial.replace(final)
        summaries.setdefault(dataset, {})[split] = summarize(rows, plan['full_count']) | {
            'annotation_sha256': plan['annotation_hash'], 'prediction_file': str(final)}
        atomic_json(args.output / 'metrics.json', summaries)
    atomic_json(args.output / 'complete.json', dict(
        complete=all(value['complete'] for group in summaries.values() for value in group.values()),
        records=sum(value['n'] for group in summaries.values() for value in group.values()),
        actual_gpu_count=1, single_process=True, protocol_sha256=sha256(protocol_path)))
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == '__main__':
    main()
