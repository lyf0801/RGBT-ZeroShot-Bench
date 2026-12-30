#!/usr/bin/env python3
"""Official ASMv2 RGB-only REC on all RGBT-GroundBench splits."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from asmv2_runtime import COMMIT, REVISION, ASMv2Runtime, parse_box
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS = ('train','val','test','testA','testB','testC')

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8*1024**2):
            h.update(block)
    return h.hexdigest()

def ground_truth(rec):
    x,y,w,h = map(int,rec[2])
    return [x,y,x+w,y+h]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'checkpoints/asmv2-13b')
    p.add_argument('--data-root', type=Path, default=DATA/'image_data')
    p.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    commit = subprocess.check_output(['git','-C',str(ROOT/'vendor/AllSeeing'),'rev-parse','HEAD'],text=True).strip()
    if commit != COMMIT:
        raise ValueError('Unexpected ASMv2 source revision')
    plans, annotations = [], {}
    for ds in a.datasets:
        for sp in a.splits:
            ann = split_path(a.split_root, ds, sp)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                path = a.data_root/'rgbtvg/rgbtvg-images/all/rgb'/rec[0]
                if not path.is_file():
                    raise FileNotFoundError(path)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression: {ann}')
            annotations[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds,sp,records,total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records',flush=True)
    if a.check_only:
        return
    for filename in ['config.json','tokenizer.model','integrity_verified.json']:
        if not (a.model/filename).is_file():
            raise FileNotFoundError(f'{a.model/filename}; see docs/model-setup.md for the model assets')
    a.output = a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True,exist_ok=True)
    lock = (a.output/'.evaluation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest = dict(model='OpenGVLab/ASMv2 official 13B',source_commit=commit,weight_revision=REVISION,
        weight_integrity=json.loads((a.model/'integrity_verified.json').read_text()),
        input_modality='RGB',input_size=[336,336],precision='FP16; no quantization',
        preprocessing='official process_images: CLIP mean-color square padding then CLIP336',
        prompt='Please provide the bounding box coordinate of the region this sentence describes: {phrase}',conversation='vicuna_v1',
        generation=dict(do_sample=False,temperature=0,top_p=None,num_beams=1,max_new_tokens=128),
        seed_policy='deterministic official greedy decoding',
        box_policy='first box in first double-bracket list; official float32 /999 * square size then undo floor-centered padding; no clipping; no GT selection',
        invalid_policy='count as miss; no resampling',annotations=annotations,limit=a.limit,
        data_root=str(a.data_root.resolve()),iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output/'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k,v in manifest.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}; use a separate output for changed protocols')
    else:
        atomic_json(protocol,manifest)
    runtime = None
    metrics_path = a.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds,sp,records,total in plans:
        path = a.output/ds/f'{sp}_predictions.jsonl'
        path.parent.mkdir(parents=True,exist_ok=True)
        rows = read_rows(path,repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached records: {path}')
        n = c50 = c70 = invalid = 0
        iou_sum = 0.0
        for i,row in enumerate(rows):
            rec = records[i]
            if (row['index'],row['filename'],row['caption'],row['gt_xyxy']) != (i,rec[0],str(rec[3]),ground_truth(rec)):
                raise ValueError(f'Resume sample mismatch: {path}:{i}')
            pred = parse_box(row['response'],row['width'],row['height'])
            iou = box_iou_float32(pred,row['gt_xyxy']) if pred is not None else 0.0
            if pred != row['pred_xyxy'] or abs(iou-row['iou']) > 1e-5:
                raise ValueError(f'Resume box/IoU mismatch: {path}:{i}')
            n+=1; c50+=int(iou>=.5); c70+=int(iou>=.7); invalid+=int(pred is None); iou_sum+=iou
        if n < len(records) and runtime is None:
            runtime = ASMv2Runtime(a.model,a.device)
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}',flush=True)
        with path.open('a',encoding='utf-8') as stream:
            for i in range(n,len(records)):
                rec = records[i]
                with Image.open(a.data_root/'rgbtvg/rgbtvg-images/all/rgb'/rec[0]) as source:
                    image = source.convert('RGB')
                w,h = image.size
                answer,prompt = runtime(image,str(rec[3]),i)
                pred,gt = parse_box(answer,w,h),ground_truth(rec)
                iou = box_iou_float32(pred,gt) if pred is not None else 0.0
                append_row(stream,dict(index=i,filename=rec[0],caption=str(rec[3]),width=w,height=h,
                    prompt=prompt,response=answer,pred_xyxy=pred,gt_xyxy=gt,iou=iou))
                n+=1; c50+=int(iou>=.5); c70+=int(iou>=.7); invalid+=int(pred is None); iou_sum+=iou
                if n%20==0 or n==len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp] = dict(n=n,full_split_n=total,complete=n==total,
            correct50=c50,correct70=c70,invalid=invalid,acc50=c50/max(n,1),acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1),prediction_file=str(path),annotation_sha256=annotations[f'{ds}/{sp}'])
        atomic_json(metrics_path,metrics)
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':
    main()
