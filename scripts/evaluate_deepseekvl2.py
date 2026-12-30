#!/usr/bin/env python3
"""Official DeepSeek-VL2 RGB-only referring grounding evaluation."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT))
import torch
from datasets.rgbt_grounding import split_path
from deepseekvl2_runtime import DeepSeekVL2Runtime, REPO_COMMIT, WEIGHT_REVISION, repo_digest
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS = ('train','val','test','testA','testB','testC')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def gt_box(rec):
    x,y,w,h=map(int,rec[2]); return [x,y,x+w,y+h]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/deepseek-vl2')
    p.add_argument('--data-root',type=Path,default=DATA/'image_data')
    p.add_argument('--split-root',type=Path,default=DATA/'ref_data_shuffled')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--reset-results',action='store_true',help='Under the evaluation lock, remove cached predictions/metrics/protocol and restart all splits')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.limit is not None and a.limit<=0: p.error('--limit must be positive')
    if subprocess.check_output(['git','-C',str(ROOT/'vendor/DeepSeek-VL2'),'rev-parse','HEAD'],text=True).strip()!=REPO_COMMIT:
        raise ValueError('Unexpected official DeepSeek-VL2 commit')
    plans=[]; annotations={}
    for ds in a.datasets:
        for sp in a.splits:
            ann=split_path(a.split_root,ds,sp); records=torch.load(ann,map_location='cpu',weights_only=False); total=len(records)
            if a.limit: records=records[:a.limit]
            for rec in records:
                image=a.data_root/'rgbtvg/rgbtvg-images/all/rgb'/rec[0]
                if not image.is_file(): raise FileNotFoundError(image)
                if not str(rec[3]).strip(): raise ValueError(f'Empty expression: {ann}')
            annotations[f'{ds}/{sp}']=sha256(ann); plans.append((ds,sp,records,total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records',flush=True)
    if a.check_only:return
    for name in ('config.json','model.safetensors.index.json','integrity_verified.json'):
        if not (a.model/name).is_file(): raise FileNotFoundError(f'{a.model/name}; see docs/model-setup.md for the model assets')
    a.output=a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()) and not a.resume: raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'.evaluation.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.reset_results:
        obsolete=list(a.output.glob('rgbtvg_*/*_predictions.jsonl'))
        obsolete += [a.output/'metrics.json',a.output/'protocol.json']
        for path in obsolete:
            if path.is_file(): path.unlink()
        print('Cleared cached results in output directory; restarting with corrected protocol',flush=True)
    manifest=dict(model='deepseek-ai/deepseek-vl2',weight_revision=WEIGHT_REVISION,
        weight_integrity=json.loads((a.model/'integrity_verified.json').read_text()),
        official_source_commit=REPO_COMMIT,official_python_sha256=repo_digest(),
        input_modality='RGB only',input_size='Official dynamic any-resolution; global 384x384 plus official-resolution 384x384 tiles',
        precision='official serving BF16 weight loading; FP32 RoPE inv_freq; no module-wide dtype cast; no quantization',prompt='official <image>\\n<|ref|>{expression}<|/ref|>. prompt; no grounding token',
        generation={'do_sample':False,'max_new_tokens':512,'use_cache':True},
        output_policy='First valid generated ref/det pair, no verbatim expression match; official integer 0..999 to original-image coordinates; no GT selection',
        invalid_policy='count as miss; no retry',annotations=annotations,limit=a.limit,
        iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol=a.output/'protocol.json'
    if protocol.exists():
        old=json.loads(protocol.read_text())
        for k,v in manifest.items():
            if old.get(k)!=v: raise ValueError(f'Protocol mismatch: {k}; old DeepSeek results cannot be reused. Stop the old job, then use --reset-results once to restart in this directory')
    else: atomic_json(protocol,manifest)
    metrics_path=a.output/'metrics.json'; metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else {}; runtime=None
    for ds,sp,records,total in plans:
        predpath=a.output/ds/f'{sp}_predictions.jsonl'; predpath.parent.mkdir(parents=True,exist_ok=True)
        rows=read_rows(predpath,repair_tail=True); n=c50=c70=invalid=0; iou_sum=0.
        if len(rows)>len(records): raise ValueError(f'Too many cached rows: {predpath}')
        for i,row in enumerate(rows):
            rec=records[i]; gt=gt_box(rec)
            if (row['index'],row['filename'],row['caption'],row['gt_xyxy'])!=(i,rec[0],str(rec[3]),gt): raise ValueError(f'Resume sample mismatch {predpath}:{i}')
            from deepseekvl2_runtime import parse_grounded_box
            box=parse_grounded_box(row['response'],row['width'],row['height'],str(rec[3])); iou=box_iou_float32(box,gt) if box else 0.
            if box!=row['pred_xyxy'] or abs(iou-row['iou'])>1e-5: raise ValueError(f'Resume box/IoU mismatch {predpath}:{i}')
            n+=1; c50+=iou>=.5; c70+=iou>=.7; invalid+=box is None; iou_sum+=iou
        if n<len(records) and runtime is None: runtime=DeepSeekVL2Runtime(a.model,a.device)
        started=time.perf_counter(); print(f'{ds}/{sp}: resuming {n}/{len(records)}',flush=True)
        with predpath.open('a',encoding='utf-8') as stream:
            for i in range(n,len(records)):
                rec=records[i]; image=a.data_root/'rgbtvg/rgbtvg-images/all/rgb'/rec[0]
                answer,box,w,h=runtime(image,str(rec[3])); gt=gt_box(rec); iou=box_iou_float32(box,gt) if box else 0.
                append_row(stream,dict(index=i,filename=rec[0],caption=str(rec[3]),width=w,height=h,
                    response=answer,pred_xyxy=box,gt_xyxy=gt,iou=iou))
                n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=box is None;iou_sum+=iou
                if n%20==0 or n==len(records):print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=dict(n=n,full_split_n=total,complete=n==total,correct50=c50,correct70=c70,
            invalid=invalid,acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=iou_sum/max(n,1),prediction_file=str(predpath),annotation_sha256=annotations[f'{ds}/{sp}'])
        atomic_json(metrics_path,metrics)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':main()
