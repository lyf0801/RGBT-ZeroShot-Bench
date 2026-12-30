#!/usr/bin/env python3
"""Eight-process OP-HRG RGB evaluation with per-split index modulo sharding."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from datasets.rgbt_grounding import split_path
from evaluate_ophrg_zenith import DATASETS, SPLITS, gt_box
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32


def merge(root, workers, split_root, limit):
    protocols = [json.loads((root / 'shards' / str(rank) / 'protocol.json').read_text()) for rank in range(workers)]
    common = {key: value for key, value in protocols[0].items() if key != 'shard_id'}
    for rank, protocol in enumerate(protocols):
        if protocol.get('shard_id') != rank or protocol.get('num_shards') != workers:
            raise ValueError(f'Worker {rank} has unexpected shard identity')
        if {key: value for key, value in protocol.items() if key != 'shard_id'} != common:
            raise ValueError('Worker protocol mismatch')

    metrics = {}
    for dataset in DATASETS:
        for split in SPLITS:
            key = f'{dataset}/{split}'
            rows = []
            for rank in range(workers):
                path = root / 'shards' / str(rank) / dataset / f'{split}_predictions.jsonl'
                part = read_rows(path)
                if any(row['index'] % workers != rank for row in part):
                    raise ValueError(f'Wrong sample ownership in {path}')
                rows.extend(part)
            rows.sort(key=lambda row: row['index'])
            ann = split_path(split_root, dataset, split)
            if hashlib.sha256(ann.read_bytes()).hexdigest() != common['annotations'][key]:
                raise ValueError(f'Annotation hash changed: {key}')
            records = torch.load(ann, map_location='cpu', weights_only=False)
            selected = records[:limit] if limit else records
            if len(rows) != len(selected):
                raise ValueError(f'Incomplete {key}: {len(rows)}/{len(selected)}')
            c50 = c70 = invalid = 0
            iou_sum = 0.0
            for index, (row, record) in enumerate(zip(rows, selected)):
                gt = gt_box(record)
                if row.get('index') != index or row.get('filename') != record[0] or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt:
                    raise ValueError(f'Prediction identity mismatch: {key}:{index}')
                pred = row.get('pred_xyxy')
                iou = box_iou_float32(pred, gt) if pred else 0.0
                row['iou'] = iou
                c50 += int(iou >= .5)
                c70 += int(iou >= .7)
                invalid += int(pred is None)
                iou_sum += iou
            output = root / dataset / f'{split}_predictions.jsonl'
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix('.jsonl.tmp')
            with temporary.open('w', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(output)
            count = len(rows)
            metrics.setdefault(dataset, {})[split] = dict(n=count, full_split_n=len(records),
                complete=count == len(records), correct50=c50, correct70=c70, invalid=invalid,
                acc50=c50/max(count, 1), acc70=c70/max(count, 1), mean_iou=iou_sum/max(count, 1),
                prediction_file=str(output))
    atomic_json(root / 'protocol.json', dict(common, parallel_workers=workers,
        sharding='within each split, global sample index modulo workers',
        merge='exact coverage, identity, annotation hash, and IoU recomputation'))
    atomic_json(root / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def forward_logs(paths, offsets):
    for rank, path in enumerate(paths):
        if not path.exists():
            continue
        with path.open('rb') as stream:
            stream.seek(offsets[rank])
            chunk = stream.read(256 * 1024)
            offsets[rank] = stream.tell()
        for line in chunk.decode('utf-8', errors='replace').splitlines():
            if line.strip():
                print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split-root', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=ROOT / 'checkpoints/ophrg-qwen3vl4b')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--merge-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.workers != 8:
        parser.error('This launcher is fixed to eight GPUs')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.parallel.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.merge_only:
        merge(root, args.workers, args.split_root, args.limit)
        return
    if torch.cuda.device_count() < args.workers:
        raise RuntimeError(f'Requires 8 scheduler-visible GPUs; found {torch.cuda.device_count()}')
    if not (args.model / 'integrity_verified.json').is_file():
        raise FileNotFoundError(f'Official verified checkpoint missing: {args.model}')

    config = dict(layout='sample_index_mod8_per_split', workers=args.workers,
                  model=str(args.model), data_root=str(args.data_root), split_root=str(args.split_root), limit=args.limit)
    config_path = root / 'parallel_mod8_config.json'
    if (root / 'protocol.json').exists() and not config_path.exists():
        raise ValueError('Output has an incompatible non-parallel run; select a new TASK_RUN_ID')
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Parallel configuration mismatch; resume with the same arguments')
    atomic_json(config_path, config)
    for rank in range(args.workers):
        print(f'GPU{rank}: each split uses sample index % 8 == {rank}', flush=True)

    worker_script = ROOT / 'scripts/custom_tasks/ophrg_worker_zenith.sh'
    procs, streams, logs, offsets = [], [], [], []
    def stop(signum, _frame):
        raise KeyboardInterrupt(f'received signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        temp = ROOT / 'runs/task_tmp/ophrg' / root.name
        temp.mkdir(parents=True, exist_ok=True)
        log = root / 'torchrun.log'
        logs.append(log)
        offsets.append(log.stat().st_size if log.exists() else 0)
        stream = log.open('a')
        streams.append(stream)
        command = ['bash', str(worker_script), '--torchrun-launch', '--standalone',
                   '--nnodes=1', '--nproc-per-node=8', '--max-restarts=0',
                   '--log-dir', str(root / 'torchrun_workers'), '--tee', '3',
                   '--no-python', 'bash', str(worker_script),
                   '--model', str(args.model), '--data-root', str(args.data_root),
                   '--split-root', str(args.split_root), '--output', str(root / 'shards'), '--resume']
        if args.limit:
            command += ['--limit', str(args.limit)]
        env = os.environ.copy()
        env['TMPDIR'] = str(temp)
        procs.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                      env=env, start_new_session=True))
        print(f'torchrun launcher pid={procs[-1].pid}; 8 ranks; log={log}', flush=True)
        while any(proc.poll() is None for proc in procs):
            forward_logs(logs, offsets)
            failed = [(rank, proc.returncode) for rank, proc in enumerate(procs) if proc.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f'Workers failed: {failed}; restart the same command to resume')
            time.sleep(2)
        forward_logs(logs, offsets)
        if any(proc.returncode for proc in procs):
            raise RuntimeError('A worker failed; inspect worker logs and rerun the same command to resume')
        merge(root, args.workers, args.split_root, args.limit)
    finally:
        for proc in procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        forward_logs(logs, offsets)
        for stream in streams:
            stream.close()


if __name__ == '__main__':
    main()
