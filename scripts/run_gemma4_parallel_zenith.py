#!/usr/bin/env python3
"""Independent Gemma 4 inference replicas; sample index modulo N in every split."""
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
from evaluate_youtuvl_zenith import gt_box
from rexseek_resume import atomic_json, read_rows
from gemma4_integrity_zenith import SPECS
from gemma4_runtime_zenith import sample_seed
from verify_mllm_zero_shot import box_iou_float32


def merge(root, workers, split_root, limit, key):
    protocols = [json.loads(((root / 'protocol.json' if workers == 1 else root / 'shards' / str(i) / 'protocol.json')).read_text()) for i in range(workers)]
    common = {k: v for k, v in protocols[0].items() if k != 'shard_id'}
    for rank, protocol in enumerate(protocols):
        if (protocol.get('shard_id') != rank or protocol.get('num_shards') != workers
                or protocol.get('model_key') != key or protocol.get('limit') != limit
                or {k: v for k, v in protocol.items() if k != 'shard_id'} != common):
            raise ValueError(f'Worker protocol mismatch at rank {rank}')
    metrics = {}
    for ds_sp, digest in common['annotations'].items():
        ds, sp = ds_sp.split('/')
        ann = split_path(split_root, ds, sp)
        if hashlib.sha256(ann.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Annotation changed: {ds_sp}')
        records = torch.load(ann, map_location='cpu', weights_only=False)
        selected = records[:limit] if limit else records
        rows = []
        for rank in range(workers):
            part = read_rows((root if workers == 1 else root / 'shards' / str(rank)) / ds / f'{sp}_predictions.jsonl')
            if any(row['index'] % workers != rank for row in part):
                raise ValueError(f'Wrong rank ownership: {ds_sp}/{rank}')
            rows.extend(part)
        rows.sort(key=lambda row: row['index'])
        if len(rows) != len(selected):
            raise ValueError(f'Incomplete {ds_sp}: {len(rows)}/{len(selected)}')
        c50 = c70 = invalid = multiple = 0
        iou_sum = 0.
        for index, (row, rec) in enumerate(zip(rows, selected)):
            gt = gt_box(rec)
            seed = sample_seed(key, ds, sp, index, rec[0], str(rec[3]))
            expected = dict(index=index, filename=rec[0], caption=str(rec[3]), gt_xyxy=gt, seed=seed)
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Prediction identity mismatch: {ds_sp}:{index}')
            box = row.get('pred_xyxy')
            iou = box_iou_float32(box, gt) if box else 0.
            row['iou'] = iou
            c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(box is None)
            multiple += int(len(row.get('candidate_boxes', [])) > 1); iou_sum += iou
        target = root / ds / f'{sp}_predictions.jsonl'
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix('.tmp')
        with temp.open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush(); os.fsync(stream.fileno())
        temp.replace(target)
        n = len(rows)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=len(records), complete=n == len(records),
            correct50=c50, correct70=c70, invalid=invalid, multiple_box_responses=multiple,
            acc50=c50/max(n, 1), acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(target))
    atomic_json(root / 'merged_protocol.json', dict(common, parallel_workers=workers,
        sharding='within every split, original sample index modulo workers',
        merge='exact identities and coverage; independently recomputed float32 IoU'))
    atomic_json(root / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def forward(logs, offsets):
    for rank, path in enumerate(logs):
        if not path.exists():
            continue
        with path.open('rb') as stream:
            stream.seek(offsets[rank]); data = stream.read(256 * 1024); offsets[rank] = stream.tell()
        for line in data.decode('utf-8', errors='replace').splitlines():
            if line.strip():
                print(f'[GPU{rank}] {line}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-key', choices=SPECS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split-root', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--merge-only', action='store_true')
    a, extra = p.parse_known_args()
    if not 1 <= a.workers <= 8:
        p.error('--workers must be between 1 and 8')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    if any(s.split('=', 1)[0] in ('--device', '--num-shards', '--shard-id', '--output', '--data-root', '--split-root', '--model-key') for s in extra):
        p.error('Launcher-managed option supplied twice')
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.parallel.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if a.merge_only:
        merge(root, a.workers, a.split_root, a.limit, a.model_key)
        return
    if torch.cuda.device_count() < a.workers:
        raise RuntimeError(f'Requires {a.workers} scheduler-visible GPUs, found {torch.cuda.device_count()}')
    config = dict(model_key=a.model_key, workers=a.workers, layout=f'sample_index_mod{a.workers}_per_split',
                  data_root=str(a.data_root), split_root=str(a.split_root), limit=a.limit, arguments=extra)
    config_path = root / 'parallel_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Parallel configuration mismatch')
    if not config_path.exists() and ((root / 'protocol.json').exists() or (root / 'merged_protocol.json').exists()):
        raise ValueError('Output has incompatible earlier layout')
    atomic_json(config_path, config)
    for rank in range(a.workers):
        print(f'GPU{rank}: every split uses sample_index % {a.workers} == {rank}', flush=True)
    procs, streams, logs, offsets = [], [], [], []

    def stop(sig, frame):
        raise KeyboardInterrupt(f'Received signal {sig}')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for rank in range(a.workers):
            shard = root if a.workers == 1 else root / 'shards' / str(rank)
            log = root / f'worker_{rank}.log'
            logs.append(log); offsets.append(log.stat().st_size if log.exists() else 0)
            streams.append(log.open('a'))
            env = os.environ.copy()
            env.update(MODEL=a.model_key, GEMMA4_MODE='worker', TASK_OUTPUT=str(shard),
                       TMPDIR=str(ROOT / 'runs/task_tmp' / a.model_key / root.name / str(rank)))
            cmd = ['bash', str(ROOT / 'scripts/custom_tasks/gemma4_entry_zenith.sh'),
                   '--device', f'cuda:{rank}', '--num-shards', str(a.workers), '--shard-id', str(rank),
                   '--data-root', str(a.data_root), '--split-root', str(a.split_root),
                   '--output', str(shard), '--resume', *extra]
            if a.limit:
                cmd += ['--limit', str(a.limit)]
            procs.append(subprocess.Popen(cmd, stdout=streams[-1], stderr=subprocess.STDOUT,
                                          env=env, start_new_session=True))
            print(f'worker={rank} logical_gpu={rank} pid={procs[-1].pid} log={log}', flush=True)
        while any(proc.poll() is None for proc in procs):
            forward(logs, offsets)
            failed = [(rank, proc.returncode) for rank, proc in enumerate(procs) if proc.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f'Worker failure {failed}; rerun the same command to resume')
            time.sleep(1)
        forward(logs, offsets)
        if any(proc.returncode for proc in procs):
            raise RuntimeError('A worker failed')
        if '--check-only' not in extra:
            merge(root, a.workers, a.split_root, a.limit, a.model_key)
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
        forward(logs, offsets)
        for stream in streams:
            stream.close()


if __name__ == '__main__':
    main()
