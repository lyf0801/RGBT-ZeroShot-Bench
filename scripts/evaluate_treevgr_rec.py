#!/usr/bin/env python3
"""TreeVGR REC with the original system prompt and the benchmark user prompt."""
import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from treevgr_rec_policy import (TASK_TEMPLATE, SYSTEM_PROMPT, GENERATION, PROCESSOR,
    COORDINATES, SELECTION, AUTHOR_REVISION, task_prompt as _task_prompt)
SPECS={'treevgr':dict(directory='treevgr-7b',repo='HaochenWang/TreeVGR-7B',
    revision='5c8b749d6ff99e916c16ad6543f36c5342ad9214',
    coordinates=COORDINATES,generation=GENERATION,processor=PROCESSOR)}
AUTHOR_TASK_TEMPLATES={}
def task_prompt(expression, model_key=None):
    return _task_prompt(expression)
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
SOURCE_FILES=('evaluate_treevgr_rec.py','treevgr_rec_policy.py','treevgr_rec_runtime.py')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:
            json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(name,path)
        fd=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if os.path.exists(name):os.unlink(name)

def image_path(data_root,filename,modality):
    name=Path(filename)
    if name.is_absolute() or '..' in name.parts:raise ValueError('Unexpected image filename')
    p=data_root/'rgbtvg/rgbtvg-images/all'/('rgb' if modality=='RGB' else 'ir')/name
    if p.is_file():return p
    if p.is_symlink():
        target=os.readlink(p);prefix='../../'
        if target.startswith(prefix):
            candidate=ROOT.parents[1]/target[len(prefix):]
            if candidate.is_file():return candidate
    raise FileNotFoundError(p)

def image_pixels(path,modality):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        storage=im.mode
        if modality=='RGB':a=np.asarray(im.convert('RGB'))
        else:
            a=np.asarray(im)
            if a.ndim==3:a=a[...,0]
            if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('Thermal input requires stored uint8 channel; no rescaling allowed')
            a=np.repeat(a[...,None],3,axis=2)
    a=np.ascontiguousarray(a)
    return a,dict(storage_mode=storage,original_size=[int(a.shape[1]),int(a.shape[0])],
        original_rgb_pixels_sha256=hashlib.sha256(a.tobytes()).hexdigest())

@contextlib.contextmanager
def model_image(path,pixels,modality,tmpdir):
    if modality=='RGB':yield path;return
    from PIL import Image
    with tempfile.TemporaryDirectory(prefix='thermal_',dir=tmpdir) as tmp:
        p=Path(tmp)/'input.png';Image.fromarray(pixels).save(p);yield p

def gt(record):
    x,y,w,h=map(float,record[2])
    if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:raise ValueError('Invalid GT annotation')
    return [x,y,x+w,y+h]

def identity(record,index,modality):
    return dict(index=index,filename=str(record[0]),caption=str(record[3]),gt_xyxy=gt(record),modality=modality)

def seed_for(key,dataset,split,index,caption):
    v=json.dumps([2026,key,dataset,split,index,caption],ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(v.encode()).digest()[:4],'big')

def cached_rows(path):
    # Never silently truncate a malformed line; no deduplication/repair policy is
    # hidden in a forward evaluator. The durable writer fsyncs every complete row.
    if not path.exists():return []
    data=path.read_bytes()
    if data and not data.endswith(b'\n'):raise ValueError('Incomplete cached tail requires separate audit: '+str(path))
    rows=[]
    for n,line in enumerate(data.splitlines(),1):
        try:rows.append(json.loads(line))
        except ValueError as e:raise ValueError(f'Malformed cached row {path}:{n}') from e
    return rows

def metrics(rows,total,path,full_total):
    n=len(rows);a=sum(r['iou']>=.5 for r in rows);b=sum(r['iou']>=.7 for r in rows)
    return dict(n=n,expected_n=total,full_split_n=full_total,complete=n==full_total,
        correct50=a,correct70=b,invalid=sum(r['pred_xyxy'] is None for r in rows),
        acc50=a/max(n,1),acc70=b/max(n,1),mean_iou=sum(r['iou'] for r in rows)/max(n,1),prediction_file=str(path.relative_to(ROOT)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-key',choices=SPECS,default='treevgr');p.add_argument('--modality',choices=('RGB','T'),required=True)
    p.add_argument('--data-root',type=Path,default=ROOT.parent/'dataset_and_pretrain_model/datasets/VG/image_data')
    p.add_argument('--split-root',type=Path,default=ROOT.parent/'dataset_and_pretrain_model/datasets/VG/ref_data_shuffled')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--output',type=Path);p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0')
    p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true')
    p.add_argument('--world-size',type=int,default=1);p.add_argument('--rank',type=int,default=0)
    a=p.parse_args()
    if a.limit is not None and a.limit<=0:p.error('limit must be positive')
    if a.world_size<=0 or not 0<=a.rank<a.world_size:p.error('Require world-size>0 and 0<=rank<world-size')
    if len(set(a.datasets))!=len(a.datasets) or len(set(a.splits))!=len(a.splits):p.error('Repeated datasets/splits forbidden')
    run_root=ROOT/('runs/custom_official_rgb' if a.modality=='RGB' else 'runs/custom_official_t')/'treevgr'
    a.output=(a.output or run_root/'full').absolute()
    if not a.output.resolve().is_relative_to(run_root.resolve()):
        p.error('TreeVGR output must be within '+str(run_root))
    if a.limit is not None and a.output.name=='full':
        p.error('Limited diagnostic output cannot be named full')
    checkpoint=ROOT/'checkpoints'/SPECS[a.model_key]['directory']
    marker=checkpoint/'integrity_verified.json'
    manifest=json.loads(marker.read_text())
    if (manifest.get('repo'),manifest.get('revision'))!=(SPECS[a.model_key]['repo'],SPECS[a.model_key]['revision']):raise ValueError('Pinned checkpoint manifest mismatch')
    for name in manifest.get('sha256',{}):
        if not (checkpoint/name).is_file():raise FileNotFoundError(checkpoint/name)
    import torch
    from datasets.rgbt_grounding import split_path
    from verify_mllm_zero_shot import box_iou_float32
    plans=[];ann_hashes={}
    for ds in a.datasets:
        for sp in a.splits:
            ann=split_path(a.split_root,ds,sp);records=torch.load(ann,map_location='cpu',weights_only=False);full_total=len(records)
            if a.limit is not None:records=records[:a.limit]
            assigned=[(i,rec) for i,rec in enumerate(records) if i%a.world_size==a.rank]
            for i,rec in assigned:
                identity(rec,i,a.modality)
                if not str(rec[3]).strip():raise ValueError('Empty caption')
                image_path(a.data_root,str(rec[0]),a.modality)
            ann_hashes[f'{ds}/{sp}']=sha(ann)
            plans.append((ds,sp,assigned,full_total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records; {a.model_key} {a.modality}; rank={a.rank}/{a.world_size}; global index % world-size == rank',flush=True)
    if a.check_only:return
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'.writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=dict(version='treevgr-project-rec-author-system-20261114-modulo-v3',model_key=a.model_key,spec=SPECS[a.model_key],
        modality=a.modality,input_policy='original RGB or stored uint8 thermal first channel repeated3; original spatial size; official native preprocessor only',
        task_template=AUTHOR_TASK_TEMPLATES.get(a.model_key,TASK_TEMPLATE),expression_policy='verbatim',single_box_policy=SELECTION,system_prompt=SYSTEM_PROMPT,assistant_prefill='<think>',author_source_revision=AUTHOR_REVISION,official_source_sha256=sha(ROOT/'vendor/TreeVGR/inference_treebench.py'),coordinate_provenance=COORDINATES,
        source_sha256={n:sha(ROOT/'scripts'/n) for n in SOURCE_FILES},annotations_sha256=ann_hashes,
        checkpoint_manifest_sha256=sha(marker),checkpoint_integrity_note='Pinned existing integrity manifest; this evaluator checks presence, not a fresh weight checksum scan',
        datasets=a.datasets,splits=a.splits,limit=a.limit,world_size=a.world_size,rank=a.rank,sharding='original global sample index % world_size == rank; limit applied before sharding',seed='sha256([2026,model,dataset,split,index,verbatim_caption])[:4] big endian',
        versions={k:importlib.metadata.version(k) for k in ('torch','transformers','Pillow')})
    protocol_path=a.output/'protocol.json'
    if protocol_path.exists():
        if not a.resume:raise FileExistsError('Use --resume for existing aligned output')
        if json.loads(protocol_path.read_text())!=protocol:raise ValueError('Aligned protocol mismatch; do not mix runs')
    elif any(x.name!='.writer.lock' for x in a.output.iterdir()):raise ValueError('Nonempty output has no protocol')
    else:atomic_json(protocol_path,protocol)
    runtime=None;allmetrics={};tmpdir=ROOT/'runs/task_tmp/treevgr_rec'/a.modality.lower()
    tmpdir.mkdir(parents=True,exist_ok=True)
    for ds,sp,indexed_records,full_total in plans:
        records=indexed_records
        path=a.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        rows=cached_rows(path)
        if len(rows)>len(records):raise ValueError('Too many cached rows: '+str(path))
        for i,row in enumerate(rows):
            global_index,record=records[i]
            expected=identity(record,global_index,a.modality)
            if any(row.get(k)!=v for k,v in expected.items()):raise ValueError(f'Cached identity mismatch {path}:{i}')
            if row.get('query')!=task_prompt(expected['caption'],a.model_key):raise ValueError('Cached task prompt mismatch')
            score=float(box_iou_float32(row['pred_xyxy'],row['gt_xyxy'])) if row['pred_xyxy'] is not None else 0.
            if abs(score-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
            _,proof=image_pixels(image_path(a.data_root,expected['filename'],a.modality),a.modality)
            if proof!=row.get('input_pixels'):raise ValueError('Cached input pixels mismatch')
        print(f'{ds}/{sp}: resuming {len(rows)}/{len(records)}',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as out:
            for i in range(len(rows),len(records)):
                global_index,rec=records[i];expected=identity(rec,global_index,a.modality)
                path_in=image_path(a.data_root,expected['filename'],a.modality);pixels,proof=image_pixels(path_in,a.modality)
                sample_seed=seed_for(a.model_key,ds,sp,global_index,expected['caption'])
                if runtime is None:
                    from treevgr_rec_runtime import Runtime
                    print('Loading native checkpoint for aligned REC...',flush=True)
                    runtime=Runtime(checkpoint,a.device);atomic_json(a.output/'loading_info.json',runtime.loading)
                with model_image(path_in,pixels,a.modality,tmpdir) as model_path:result=runtime(model_path,expected['caption'],sample_seed)
                if result.get('query')!=task_prompt(expected['caption'],a.model_key):raise ValueError('Runtime task prompt diverged')
                box=result['pred_xyxy'];score=float(box_iou_float32(box,expected['gt_xyxy'])) if box is not None else 0.
                row=dict(expected,**result,sample_seed=sample_seed,input_pixels=proof,iou=score)
                out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');out.flush();os.fsync(out.fileno());rows.append(row)
                if (i+1)%20==0 or i+1==len(records):
                    m=metrics(rows,len(records),path,full_total)
                    print(f'{ds}/{sp} {i+1}/{len(records)} global_index={global_index} rank={a.rank}/{a.world_size} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
                    allmetrics.setdefault(ds,{})[sp]=m;atomic_json(a.output/'metrics.json',allmetrics)
        allmetrics.setdefault(ds,{})[sp]=metrics(rows,len(records),path,full_total);atomic_json(a.output/'metrics.json',allmetrics)
    if a.limit is None:atomic_json(a.output/'complete.json',dict(complete=True,world_size=a.world_size,rank=a.rank,records=sum(m['n'] for v in allmetrics.values() for m in v.values()),protocol_sha256=sha(protocol_path)))
    print('Aligned evaluation complete: '+str(a.output/'metrics.json'),flush=True)

if __name__=='__main__':main()
