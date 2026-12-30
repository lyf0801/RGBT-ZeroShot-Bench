#!/usr/bin/env python3
"""Independent GPU replicas, deterministic sample shards, verified canonical merge."""
import argparse
import fcntl
import json
import os
import subprocess
import signal
import sys
import time
from pathlib import Path
from rexseek_resume import atomic_json, read_rows
from evaluate_vlxseek_zenith import box_iou_float32, gt_box, split_path
import torch

ROOT = Path(__file__).resolve().parents[1]

def merge(root, workers):
    protocols = [json.loads((root/'shards'/str(i)/'protocol.json').read_text()) for i in range(workers)]
    base = {k:v for k,v in protocols[0].items() if k != 'shard_id'}
    for i, protocol in enumerate(protocols):
        assert protocol['shard_id'] == i and protocol['num_shards'] == workers
        assert {k:v for k,v in protocol.items() if k != 'shard_id'} == base, 'Worker protocol mismatch'
    metrics = {}
    for key in base['annotations']:
        ds, sp = key.split('/')
        rows = []
        for i in range(workers):
            part = read_rows(root/'shards'/str(i)/ds/f'{sp}_predictions.jsonl')
            assert all(r['index'] % workers == i for r in part), 'Wrong shard assignment'
            rows.extend(part)
        rows.sort(key=lambda r:r['index'])
        # Verify coverage against the same annotations used by each evaluator.
        ann_root = Path(json.loads((root/'parallel_config.json').read_text())['split_root'])
        ann=split_path(ann_root,ds,sp)
        import hashlib
        assert hashlib.sha256(ann.read_bytes()).hexdigest()==base['annotations'][key], 'Annotation changed before merge'
        records = torch.load(ann, map_location='cpu', weights_only=False)
        full_n = len(records)
        if base['limit'] is not None:
            records = records[:base['limit']]
        assert len(rows) == len(records), f'Incomplete {key}: {len(rows)}/{len(records)}'
        c50=c70=invalid=multiple=0; total_iou=0.
        for index, (row, rec) in enumerate(zip(rows,records)):
            assert row['index'] == index and row['filename'] == rec[0]
            assert row['caption'] == str(rec[3]) and row['gt_xyxy'] == gt_box(rec)
            pred = row.get('pred_xyxy'); value = box_iou_float32(pred,gt_box(rec)) if pred else 0.
            row['iou']=value; c50+=int(value>=.5);c70+=int(value>=.7)
            invalid+=int(pred is None);multiple+=int(len(row.get('candidate_boxes',[]))>1);total_iou+=value
        target=root/ds/f'{sp}_predictions.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.tmp')
        with temp.open('w') as stream:
            for row in rows: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
        temp.replace(target)
        n=len(rows)
        metrics.setdefault(ds,{})[sp]=dict(n=n,full_split_n=full_n,complete=n==full_n,
            correct50=c50,correct70=c70,invalid=invalid,multi_box_responses=multiple,acc50=c50/max(n,1),acc70=c70/max(n,1),
            mean_iou=total_iou/max(n,1),prediction_file=str(target))
    atomic_json(root/'protocol.json',dict(base,parallel_workers=workers,merge='global sample index; independent IoU recomputation'))
    atomic_json(root/'metrics.json',metrics)
    print(json.dumps(metrics,indent=2),flush=True)

def forward_worker_logs(paths, offsets):
    """Copy new worker output to scheduler stdout while retaining per-rank logs."""
    for rank, path in enumerate(paths):
        if not path.exists():
            continue
        with path.open('rb') as stream:
            stream.seek(offsets[rank])
            chunk = stream.read(256 * 1024)
            offsets[rank] = stream.tell()
        for line in chunk.decode('utf-8', errors='replace').splitlines():
            if line.strip():
                print(f'[GPU{rank}] {line}', flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--merge-only',action='store_true')
    args,extra=parser.parse_known_args()
    if args.workers < 1:parser.error('workers must be positive')
    if any(x.split('=',1)[0] in ('--output','--shard-id','--num-shards','--device') for x in extra):
        parser.error('Shard/output/device flags are managed by this launcher')
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.parallel.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.merge_only:merge(root,args.workers);return
    if torch.cuda.device_count()<args.workers:
        raise RuntimeError(f'Need {args.workers} visible GPUs; got {torch.cuda.device_count()}. Preserve the scheduler GPU allocation.')
    default_split=str(ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled')
    split_root=extra[extra.index('--split-root')+1] if '--split-root' in extra else next((x.split('=',1)[1] for x in extra if x.startswith('--split-root=')),default_split)
    config=dict(workers=args.workers,arguments=extra,split_root=split_root)
    cfg=root/'parallel_config.json'
    if not cfg.exists() and (root/'protocol.json').exists():
        raise ValueError('Output contains an earlier single-worker run; do not mix layouts. Set a different TASK_RUN_ID.')
    if cfg.exists() and json.loads(cfg.read_text()) != config:raise ValueError('Parallel configuration mismatch; use the original arguments')
    atomic_json(cfg,config)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}; stopping workers')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    processes=[];streams=[];log_paths=[];log_offsets=[]
    try:
        for i in range(args.workers):
            shard=root/'shards'/str(i)
            command=['bash',str(ROOT/'scripts/custom_tasks/vlxseek_worker_zenith.sh'),
                '--device',f'cuda:{i}','--num-shards',str(args.workers),'--shard-id',str(i),*extra]
            env=os.environ.copy()
            env['TASK_OUTPUT']=str(shard)
            env['TMPDIR']=str(ROOT/'runs/task_tmp/vlxseek_parallel'/root.name/str(i))
            log_path=root/f'worker_{i}.log'
            log_paths.append(log_path)
            log_offsets.append(log_path.stat().st_size if log_path.exists() else 0)
            stream=log_path.open('a');streams.append(stream)
            processes.append(subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True))
            print(f'worker={i} logical_gpu={i} pid={processes[-1].pid} log={root}/worker_{i}.log',flush=True)
        while any(p.poll() is None for p in processes):
            forward_worker_logs(log_paths,log_offsets)
            failures=[(i,p.returncode) for i,p in enumerate(processes) if p.poll() not in (None,0)]
            if failures:raise RuntimeError(f'Worker failed: {failures}; inspect worker logs. Restart the same command to resume.')
            time.sleep(1)
        forward_worker_logs(log_paths,log_offsets)
        if any(p.returncode for p in processes):raise RuntimeError('Worker failure; inspect logs')
        if '--check-only' not in extra:merge(root,args.workers)
    finally:
        for p in processes:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in processes:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
        forward_worker_logs(log_paths,log_offsets)
        for stream in streams:stream.close()

if __name__=='__main__':main()
