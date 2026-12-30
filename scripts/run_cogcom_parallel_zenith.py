#!/usr/bin/env python3
"""Eight-worker RGB evaluation with split-local sample-index modulo sharding."""
import argparse, fcntl, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from cogcom_data_zenith import split_path
from evaluate_cogcom_zenith import DATASETS,SPLITS,gt_box
from rexseek_resume import atomic_json,read_rows
from verify_mllm_zero_shot import box_iou_float32
import torch

def merge(root,workers,split_root,limit):
    protocols=[json.loads((root/'shards'/str(i)/'protocol.json').read_text()) for i in range(workers)]
    common={k:v for k,v in protocols[0].items() if k!='shard_id'}
    for i,p in enumerate(protocols):
        if p.get('shard_id')!=i or p.get('num_shards')!=workers or {k:v for k,v in p.items() if k!='shard_id'}!=common:
            raise ValueError(f'Worker protocol mismatch at rank {i}')
    metrics={}
    for key in common['annotations']:
        ds,sp=key.split('/');ann=split_path(split_root,ds,sp)
        if hashlib.sha256(ann.read_bytes()).hexdigest()!=common['annotations'][key]: raise ValueError(f'Annotation changed: {key}')
        records=torch.load(ann,map_location='cpu',weights_only=False);selected=records[:limit] if limit else records
        rows=[]
        for rank in range(workers):
            part=read_rows(root/'shards'/str(rank)/ds/f'{sp}_predictions.jsonl')
            if any(r['index']%workers!=rank for r in part):raise ValueError(f'Wrong rank ownership: {key}/{rank}')
            rows.extend(part)
        rows.sort(key=lambda r:r['index'])
        if len(rows)!=len(selected):raise ValueError(f'Incomplete {key}: {len(rows)}/{len(selected)}')
        c50=c70=invalid=multiple=0;total_iou=0.
        for i,(row,record) in enumerate(zip(rows,selected)):
            gt=gt_box(record)
            if row.get('index')!=i or row.get('filename')!=record[0] or row.get('caption')!=str(record[3]) or row.get('gt_xyxy')!=gt:
                raise ValueError(f'Prediction identity mismatch {key}:{i}')
            pred=row.get('pred_xyxy');iou=box_iou_float32(pred,gt) if pred else 0.
            row['iou']=iou;c50+=int(iou>=.5);c70+=int(iou>=.7);invalid+=int(pred is None)
            multiple+=int(len(row.get('candidate_boxes',[]))>1);total_iou+=iou
        target=root/ds/f'{sp}_predictions.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix('.tmp')
        with temp.open('w',encoding='utf-8') as out:
            for row in rows:out.write(json.dumps(row,ensure_ascii=False)+'\n')
            out.flush();os.fsync(out.fileno())
        temp.replace(target);n=len(rows)
        metrics.setdefault(ds,{})[sp]=dict(n=n,full_split_n=len(records),complete=n==len(records),correct50=c50,correct70=c70,
            invalid=invalid,multiple_box_responses=multiple,acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=total_iou/max(n,1),prediction_file=str(target))
    atomic_json(root/'protocol.json',dict(common,parallel_workers=workers,
        sharding='within each split, global sample index modulo workers',merge='exact coverage and independent float32 IoU recomputation'))
    atomic_json(root/'metrics.json',metrics);print(json.dumps(metrics,indent=2),flush=True)

def forward(paths,offsets):
    for rank,path in enumerate(paths):
        if not path.exists():continue
        with path.open('rb') as stream:stream.seek(offsets[rank]);data=stream.read(256*1024);offsets[rank]=stream.tell()
        for line in data.decode('utf-8',errors='replace').splitlines():
            if line.strip():print(f'[GPU{rank}] {line}',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--split-root',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--merge-only',action='store_true');a,extra=p.parse_known_args()
    if not 1 <= a.workers <= 8: p.error('--workers must be between 1 and 8 (default: 8)')
    if any(x.split('=',1)[0] in ('--output','--device','--num-shards','--shard-id','--data-root','--split-root') for x in extra):p.error('Launcher-managed option supplied twice')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=True);lock=(root/'.parallel.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.merge_only:merge(root,a.workers,a.split_root,a.limit);return
    if torch.cuda.device_count()<a.workers:raise RuntimeError(f'Requires {a.workers} scheduler-visible GPUs, found {torch.cuda.device_count()}')
    cfg=dict(workers=a.workers,layout=f'sample_index_mod{a.workers}_per_split',data_root=str(a.data_root),split_root=str(a.split_root),limit=a.limit,arguments=extra)
    cfgpath=root/'parallel_config.json'
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=cfg:raise ValueError('Parallel configuration mismatch')
    if not cfgpath.exists() and (root/'protocol.json').exists():raise ValueError('Output has incompatible earlier layout')
    atomic_json(cfgpath,cfg)
    for rank in range(a.workers):print(f'GPU{rank}: each split uses sample_index % {a.workers} == {rank}',flush=True)
    procs=[];streams=[];logs=[];offsets=[];worker=ROOT/'scripts/custom_tasks/cogcom_worker_zenith.sh'
    def stop(sig,_):raise KeyboardInterrupt(f'received signal {sig}')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
      for rank in range(a.workers):
        shard=root/'shards'/str(rank);log=root/f'worker_{rank}.log';log.parent.mkdir(parents=True,exist_ok=True)
        logs.append(log);offsets.append(log.stat().st_size if log.exists() else 0);streams.append(log.open('a'))
        env=os.environ.copy();env['TASK_OUTPUT']=str(shard);env['TMPDIR']=str(ROOT/'runs/task_tmp/cogcom'/root.name/str(rank))
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        allocated=visible.split(',') if visible else [str(i) for i in range(torch.cuda.device_count())]
        env.update(CUDA_VISIBLE_DEVICES=allocated[rank],RANK='0',LOCAL_RANK='0',WORLD_SIZE='1',LOCAL_WORLD_SIZE='1',COGCOM_SHARD_ID=str(rank))
        for key in ('MASTER_ADDR','MASTER_PORT','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE'):
            env.pop(key,None)
        cmd=['bash',str(worker),'--device','cuda:0','--num-shards',str(a.workers),'--shard-id',str(rank),'--data-root',str(a.data_root),'--split-root',str(a.split_root),'--output',str(shard),'--resume',*extra]
        if a.limit:cmd+=['--limit',str(a.limit)]
        procs.append(subprocess.Popen(cmd,stdout=streams[-1],stderr=subprocess.STDOUT,env=env,start_new_session=True))
        print(f'worker={rank} logical_gpu={rank} pid={procs[-1].pid} log={log}',flush=True)
      while any(x.poll() is None for x in procs):
        forward(logs,offsets);failed=[(i,x.returncode) for i,x in enumerate(procs) if x.poll() not in (None,0)]
        if failed:raise RuntimeError(f'Worker failure {failed}; rerun same command to resume')
        time.sleep(1)
      forward(logs,offsets)
      if any(x.returncode for x in procs):raise RuntimeError('A worker failed')
      if '--check-only' not in extra:merge(root,a.workers,a.split_root,a.limit)
    finally:
      for proc in procs:
        if proc.poll() is None:
          try:os.killpg(proc.pid,signal.SIGTERM)
          except ProcessLookupError:pass
      for proc in procs:
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
          try:os.killpg(proc.pid,signal.SIGKILL)
          except ProcessLookupError:pass
          proc.wait()
      forward(logs,offsets)
      for stream in streams:stream.close()
if __name__=='__main__':main()
