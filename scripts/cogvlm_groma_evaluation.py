#!/usr/bin/env python3
"""Single-image REC evaluation for CogVLM and Groma."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

from rec_paths import output_path
from cogvlm_groma_runtime import (COGVLM_PROMPT,
                                   checkpoint_identity, groma_instructions, sha256, verify_weights)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def atomic_json(path, value):
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def template_plan(seed, dataset, split, n):
    # Author policy is random.choice over six templates. Freeze the stream for
    # every full split before resume so restart never changes a sample's text.
    salt = hashlib.sha256(f'{seed}:{dataset}:{split}'.encode()).digest()
    generator = random.Random(int.from_bytes(salt, 'big'))
    choices = range(len(groma_instructions()))
    return [generator.choice(choices) for _ in range(n)]


def image_path(image_root, filename, modality, home):
    candidate = image_root/('rgb' if modality == 'RGB' else 'ir')/filename
    if candidate.is_file():
        return candidate
    if candidate.is_symlink():
        target = os.readlink(candidate)
        if target.startswith('../../'):
            relocated = home/target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(candidate)


def load_image(path, modality):
    import numpy as np
    from PIL import Image
    with Image.open(path) as original:
        mode = original.mode
        if modality == 'RGB':
            pixels = np.asarray(original.convert('RGB')).copy()
        else:
            pixels = np.asarray(original)
            if pixels.ndim == 3:
                pixels = pixels[..., 0]
            if pixels.ndim != 2 or pixels.dtype != np.uint8:
                raise ValueError(f'Expected stored uint8 thermal channel: {path}, {mode}/{pixels.dtype}/{pixels.shape}')
            pixels = np.repeat(pixels[..., None], 3, axis=2)
    return Image.fromarray(np.ascontiguousarray(pixels)), mode, hashlib.sha256(pixels.tobytes()).hexdigest()


def iou(prediction, target):
    import numpy as np
    if prediction is None:
        return 0.
    a, b = np.asarray(prediction, dtype=np.float32), np.asarray(target, dtype=np.float32)
    overlap = np.maximum(np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]), np.float32(0))
    intersection = overlap.prod()
    area = np.maximum(a[2:]-a[:2], 0).prod()+np.maximum(b[2:]-b[:2], 0).prod()-intersection
    return float(intersection/area) if area > 0 else 0.


def identity(dataset, split, index, record, modality):
    x, y, width, height = map(float, record[2])
    return dict(dataset=dataset, split=split, index=index, filename=str(record[0]),
                input_phrase=str(record[3]), modality=modality, gt_xyxy=[x, y, x+width, y+height])


def read_rows(path, expected, templates, key):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding='utf8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.endswith('\n'):
                raise ValueError(f'Incomplete JSONL tail; inspect before resuming: {path}:{line_number}')
            row = json.loads(line)
            index = len(rows)
            if index >= len(expected) or any(row.get(name) != value for name, value in expected[index].items()):
                raise ValueError(f'Resume identity mismatch: {path}:{line_number}')
            if key == 'groma' and row.get('template_index') != templates[index]:
                raise ValueError(f'Resume Groma template mismatch: {path}:{line_number}')
            if abs(iou(row.get('pred_xyxy'), row['gt_xyxy'])-row['iou']) > 1e-6:
                raise ValueError(f'Resume IoU mismatch: {path}:{line_number}')
            rows.append(row)
    return rows


def metrics(rows, total):
    n = len(rows)
    c50, c70 = sum(x['iou'] >= .5 for x in rows), sum(x['iou'] >= .7 for x in rows)
    return dict(n=n, full_split_n=total, complete=n == total, correct50=c50, correct70=c70,
                acc50=c50/max(n, 1), acc70=c70/max(n, 1),
                mean_iou=sum(x['iou'] for x in rows)/max(n, 1), invalid=sum(x['pred_xyxy'] is None for x in rows))


def source_files(model):
    return [f'scripts/evaluate_{model}.py', 'scripts/cogvlm_groma_evaluation.py',
            'scripts/cogvlm_groma_runtime.py', 'scripts/rec_paths.py']


def main(model, runtime_class):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(model=model)
    parser.add_argument('--modality', choices=('RGB', 'T'), required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--split-root', type=Path)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--log-interval', type=int, default=20)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if (args.limit is not None and args.limit <= 0) or args.log_interval <= 0:
        parser.error('limit and log interval must be positive')
    home = ROOT.parents[1]
    data = ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
    args.data_root = (args.data_root or data/'image_data').resolve()
    args.split_root = (args.split_root or data/'ref_data_shuffled').resolve()
    args.output = output_path(ROOT, model, args.modality, args.output, args.limit, parser)
    import torch
    from PIL import Image
    plans, annotation_hashes, template_hashes = [], {}, {}
    seen = set()
    for dataset in args.datasets:
        for split in args.splits:
            annotation = args.split_root/dataset/f'{dataset}_{split}.pth'
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            total = len(records)
            templates = template_plan(args.seed, dataset, split, total) if args.model == 'groma' else [None]*total
            if args.limit:
                records, templates = records[:args.limit], templates[:args.limit]
            paths = []
            expected = []
            for index, record in enumerate(records):
                if not str(record[3]).strip():
                    raise ValueError(f'Empty expression: {annotation}:{index}')
                path = image_path(args.data_root/'rgbtvg/rgbtvg-images/all', str(record[0]), args.modality, home)
                paths.append(path)
                expected.append(identity(dataset, split, index, record, args.modality))
                if path not in seen:
                    with Image.open(path) as image:
                        if args.modality == 'T' and image.mode not in ('L', 'RGB', 'RGBA'):
                            raise ValueError(f'Unsupported thermal storage: {image.mode}/{path}')
                        image.verify()
                    seen.add(path)
            annotation_hashes[f'{dataset}/{split}'] = sha256(annotation)
            template_hashes[f'{dataset}/{split}'] = hashlib.sha256(json.dumps(templates).encode()).hexdigest()
            plans.append((dataset, split, expected, paths, templates, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions, {len(seen)} unique {args.modality} images', flush=True)
    identity_metadata = checkpoint_identity(args.model)
    if args.check_only:
        print(json.dumps(dict(model=args.model, modality=args.modality, output=str(args.output),
                              checkpoint_identity=identity_metadata, template_assignment_sha256=template_hashes), ensure_ascii=False), flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = [ROOT / name for name in source_files(model)]
    if args.model == 'groma':
        sources += [ROOT/'vendor/Groma/groma/eval/eval_rec.py', ROOT/'vendor/Groma/groma/data/datasets/refcoco_rec.py',
                    ROOT/'vendor/Groma/groma/model/groma.py', ROOT/'vendor/Groma/PROVENANCE.json']
    settings = dict(schema='cogvlm-groma-rec-v1', model=args.model, modality=args.modality,
        data_root=str(args.data_root), split_root=str(args.split_root), datasets=args.datasets, splits=args.splits,
        limit=args.limit, batch_size=1, device=args.device, seed=args.seed, checkpoint=identity_metadata,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in sources},
        annotations=annotation_hashes, template_assignment_sha256=template_hashes,
        input='original dataset image; T uint8 stored first channel repeated 3x; native model transforms only',
        task_prompt=COGVLM_PROMPT if args.model == 'cogvlm' else groma_instructions(),
        expression_case='preserved',
        template_sampler='random.Random(SHA256(seed:dataset:split)).choice(author 6 templates), frozen per full split' if args.model == 'groma' else None,
        native_contract={'cogvlm': 'official caption2box template, base chat, 490/BF16, greedy max_new_tokens128; first emitted integer1000 box',
                         'groma': 'official MMDetection/OpenCV448 resize/normalize/pad; six author templates; greedy3 native region token; first emitted region'}[args.model],
        single_box_policy='first returned language-selected candidate; no GT selection',
        metric='float32 IoU >=0.5/0.7 in original pixels; invalid predictions count as failures')
    protocol_path = args.output/'protocol.json'
    if not protocol_path.exists() and any(x.name != '.evaluation.lock' for x in args.output.iterdir()):
        raise ValueError('Nonempty output has no protocol')
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != settings:
        raise ValueError('Protocol mismatch; use a separate run directory')
    atomic_json(protocol_path, settings)
    verify_weights(args.model)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.set_device(args.device)
        torch.cuda.manual_seed(args.seed)
    runtime, summaries = None, {}
    for dataset, split, expected, paths, templates, total in plans:
        directory = args.output/dataset
        directory.mkdir(exist_ok=True)
        prediction_path = directory/f'{split}_predictions.jsonl'
        rows = read_rows(prediction_path, expected, templates, args.model)
        print(f'{dataset}/{split}: resuming {len(rows)}/{len(expected)}', flush=True)
        if len(rows) < len(expected) and runtime is None:
            runtime = runtime_class(args.device)
            atomic_json(args.output/'runtime.json', dict(runtime.loading, python=sys.executable, torch=torch.__version__))
        started = time.perf_counter()
        with prediction_path.open('a', encoding='utf8') as stream:
            for index in range(len(rows), len(expected)):
                image, mode, pixel_hash = load_image(paths[index], args.modality)
                if args.device.startswith('cuda'):
                    torch.cuda.synchronize(args.device)
                t0 = time.perf_counter()
                result = runtime(image, expected[index]['input_phrase'], templates[index])
                if args.device.startswith('cuda'):
                    torch.cuda.synchronize(args.device)
                elapsed = time.perf_counter()-t0
                pred = result.get('pred_xyxy')
                if pred is not None and (len(pred) != 4 or not all(math.isfinite(float(x)) for x in pred) or pred[2] <= pred[0] or pred[3] <= pred[1]):
                    result['raw_invalid_pred_xyxy'], result['pred_xyxy'] = pred, None
                    result['parse_error'] = 'nonfinite_or_degenerate_first_box'
                    pred = None
                row = dict(expected[index], **result, iou=iou(pred, expected[index]['gt_xyxy']),
                           width=image.width, height=image.height, stored_image_mode=mode,
                           original_pixel_sha256=pixel_hash, forward_seconds=elapsed)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
                rows.append(row)
                if index == 0 or (index+1) % args.log_interval == 0 or index+1 == len(expected):
                    current = metrics(rows, total)
                    print(f'{dataset}/{split} {len(rows)}/{len(expected)} Acc50={100*current["acc50"]:.2f} Acc70={100*current["acc70"]:.2f} invalid={current["invalid"]} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        summaries.setdefault(dataset, {})[split] = metrics(rows, total)
        atomic_json(args.output/'metrics.json', summaries)
    print(f'{args.model} {args.modality} evaluation completed: {args.output}', flush=True)
