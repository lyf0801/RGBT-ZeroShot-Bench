"""Evaluate independent frozen Qwen replicas and merge split results by sample index."""
import argparse
from datetime import timedelta
import fcntl
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist

from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

ROOT = Path(__file__).resolve().parents[1]


def shard_file(output, rank, dataset, split):
    return output / '.shards' / f'rank_{rank:02d}' / dataset / f'{split}_predictions.jsonl'


def infer_row(evaluator, predictor, device, paths, identity):
    rgb_path, thermal_path = paths[identity['filename']]
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert('RGB'))
        width, height = image.size
    thermal, mode = evaluator.read_thermal(thermal_path)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = predictor(rgb_path, thermal, identity['caption'])
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    if (result['width'], result['height']) != (width, height):
        raise ValueError('Native output dimensions differ')
    box = result['pred_xyxy']
    iou = float(box_iou_float32(box, identity['gt_xyxy'])) if box is not None else 0.0
    return {
        **identity, **result, 'iou': iou, 'thermal_mode': mode,
        'rgb_pixels_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
        'thermal_pixels_sha256': hashlib.sha256(thermal.tobytes()).hexdigest(),
        'predictor_seconds': elapsed, 'fusion': 'A+B',
    }


def load_protocol(evaluator, args, annotations, environment, workers):
    output = args.output
    path = output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()).get('version') != 2:
        raise ValueError(f'Old RGB-T protocol in {output}; fresh evaluation needs empty output')
    if not path.exists() and any(output.rglob('*_predictions.jsonl')):
        raise ValueError(f'Predictions without protocol in {output}')
    protocol = evaluator.protocol(args, annotations)
    protocol.update(environment, distributed=True, single_process=False,
                    world_size=workers, sharding='original index modulo world size within each split')
    if path.exists():
        saved = json.loads(path.read_text())
        changed = sorted(key for key in saved.keys() | protocol.keys()
                         if saved.get(key) != protocol.get(key))
        if changed:
            raise ValueError(f'Protocol mismatch at {output}: {", ".join(changed)}')
    else:
        atomic_json(path, protocol)
    return evaluator.sha256(path)


def merge_split(evaluator, output, dataset, split, expected, world_size):
    path = output / dataset / f'{split}_predictions.jsonl'
    merged = [None] * len(expected)
    for rank in range(world_size):
        rank_path = shard_file(output, rank, dataset, split)
        rank_rows = read_rows(rank_path)
        rank_expected = expected[rank::world_size]
        evaluator.verify_rows(rank_rows, rank_expected, rank_path)
        if len(rank_rows) != len(rank_expected):
            raise ValueError(f'Incomplete shard: {rank_path}')
        merged[rank::world_size] = rank_rows

    if path.exists():
        if read_rows(path) != merged:
            raise ValueError(f'Merged predictions disagree with rank shards: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.jsonl.tmp')
        with temporary.open('w', encoding='utf8') as stream:
            for row in merged:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    return merged


def main(model_name, output, argv, environment, *, check_only):
    evaluator = import_module(f'evaluate_{model_name}_rgbt')
    parser = argparse.ArgumentParser(description=__doc__)
    data = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
    parser.add_argument('--data-root', type=Path, default=data / 'image_data')
    parser.add_argument('--split-root', type=Path, default=data / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=evaluator.DATASETS, default=list(evaluator.DATASETS))
    parser.add_argument('--splits', nargs='+', choices=evaluator.SPLITS, default=list(evaluator.SPLITS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--log-interval', type=int, default=20)
    args = parser.parse_args(argv)
    args.output, args.home = output.resolve(), ROOT.parents[1]
    output = args.output
    if (args.limit is not None and args.limit <= 0) or args.log_interval <= 0:
        parser.error('Limit and log interval must be positive')
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.splits)) != len(args.splits):
        parser.error('Duplicate dataset or split')
    if any(output.is_relative_to(ROOT / 'runs' / family)
           for family in ('custom_official_rgb', 'custom_official_t')):
        parser.error('RGB and T outputs are protected')
    production = output.is_relative_to(ROOT / 'runs/custom_official_rgbt')
    if production and (output != ROOT / 'runs/custom_official_rgbt' / model_name / 'full'
                       or args.limit is not None or args.datasets != list(evaluator.DATASETS)
                       or args.splits != list(evaluator.SPLITS)):
        parser.error('Production output requires the complete default benchmark')

    torch.set_num_threads(4)
    if check_only:
        plans, _, paths, info = evaluator.make_plans(args, check_headers=True)
        print(json.dumps({'splits': len(plans), 'records': sum(len(p[3]) for p in plans),
                          **info, **environment}, ensure_ascii=False), flush=True)
        return

    rank, local_rank, workers = (int(os.environ[key]) for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    expected_workers = int(os.environ['QWEN_RGBT_GPUS'])
    if (workers != expected_workers or workers not in (2, 8)
            or rank != local_rank or (production and workers != 8)):
        raise ValueError('Expected one node with eight production GPUs or two diagnostic GPUs')
    device = f'cuda:{local_rank}'
    torch.cuda.set_device(device)
    dist.init_process_group('gloo', timeout=timedelta(hours=4))
    try:
        run(evaluator, model_name, args, output, environment, rank, workers, device)
    finally:
        dist.destroy_process_group()


def run(evaluator, model_name, args, output, environment, rank, workers, device):
    rank_dir = output / '.shards' / f'rank_{rank:02d}'
    rank_dir.mkdir(parents=True, exist_ok=True)
    with (rank_dir / '.evaluation.lock').open('a') as rank_lock:
        fcntl.flock(rank_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (output / '.evaluation.lock').open('a') as root_lock:
            if rank == 0:
                fcntl.flock(root_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evaluate(evaluator, model_name, args, output, rank_dir, environment, rank, workers, device)


def evaluate(evaluator, model_name, args, output, rank_dir, environment, rank, workers, device):
    plans, annotations, paths, info = evaluator.make_plans(args, check_headers=rank == 0)
    if rank == 0:
        print(f'Preflight passed: {len(plans)} splits, {sum(len(p[3]) for p in plans)} expressions, '
              f'{len(paths)} paired images', flush=True)
        protocol_hash = load_protocol(evaluator, args, annotations, environment, workers)
        atomic_json(output / 'paired_preflight.json', info)
    dist.barrier()

    predictor = None
    metrics = {}
    for dataset, split, _, expected, full_count in plans:
        path = shard_file(output, rank, dataset, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        identities = expected[rank::workers]
        rows = read_rows(path, repair_tail=True)
        evaluator.verify_rows(rows, identities, path)
        print(f'{dataset}/{split}: rank {rank} resuming {len(rows)}/{len(identities)}', flush=True)
        if len(rows) < len(identities):
            if predictor is None:
                runtime = import_module(f'{model_name}_rgbt_runtime')
                predictor = runtime.Runtime(device)
                atomic_json(rank_dir / 'runtime.json', {
                    'device': device, 'rank': rank, 'world_size': workers, 'loading': predictor.loading,
                    'parameters': sum(p.numel() for p in predictor.model.parameters()),
                    'trainable_parameters': sum(p.numel() for p in predictor.model.parameters()
                                                if p.requires_grad),
                    **environment,
                })
            start = time.perf_counter()
            with path.open('a', encoding='utf8') as stream:
                for identity in identities[len(rows):]:
                    row = infer_row(evaluator, predictor, device, paths, identity)
                    evaluator.verify_rows([row], [identity], path)
                    append_row(stream, row)
                    rows.append(row)
                    if len(rows) == 1 or len(rows) % args.log_interval == 0 or len(rows) == len(identities):
                        score = evaluator.summary(rows, full_count, len(identities))
                        print(f'{dataset}/{split} rank={rank} {len(rows)}/{len(identities)} '
                              f'index={row["index"]} Acc50={100 * score["acc50"]:.2f} '
                              f'Acc70={100 * score["acc70"]:.2f} invalid={score["invalid"]} '
                              f'elapsed={time.perf_counter() - start:.1f}s', flush=True)
        dist.barrier()
        if rank == 0:
            merged = merge_split(evaluator, output, dataset, split, expected, workers)
            metrics.setdefault(dataset, {})[split] = evaluator.summary(merged, full_count, len(expected))
            atomic_json(output / 'metrics.json', metrics)
        dist.barrier()

    if rank == 0:
        results = [result for splits in metrics.values() for result in splits.values()]
        atomic_json(output / 'complete.json', {
            'selected_complete': all(result['selected_complete'] for result in results),
            'complete': all(result['complete'] for result in results),
            'records': sum(result['n'] for result in results),
            'actual_gpu_count': workers, 'single_process': False, 'protocol_sha256': protocol_hash,
        })
        print(f'Qwen RGB-T {model_name}: selected splits complete', flush=True)
