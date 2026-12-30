#!/usr/bin/env python3
"""DeepSeek-VL2 RGB-T: current native ref/det REC and frozen projected visual raw sum."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
from deepseekvl2_runtime import parse_grounded_box, REPO_COMMIT, WEIGHT_REVISION, repo_digest
PROMPT='<image>'+chr(10)+'<|ref|>{ref_sentence}<|/ref|>.'
def task_prompt(expression):return PROMPT.format(ref_sentence=expression)
MODEL_REPO = 'deepseek-ai/deepseek-vl2'
MODEL_REVISION = WEIGHT_REVISION
IDENTITY_FIELDS = ('index','filename','caption','gt_xyxy','input_modality')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def resolve_image(path, home):
    path = Path(path)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = home/target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def read_thermal(path):
    with Image.open(path) as image:
        mode = image.mode
        array = np.asarray(image)
    if array.ndim == 3:
        array = array[...,0]
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError(f'Expected stored uint8 thermal channel, got {mode}/{array.dtype}/{array.shape}: {path}')
    return np.ascontiguousarray(np.repeat(array[...,None],3,axis=2)), mode


def gt_box(rec):
    x,y,w,h = map(int,rec[2])
    if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:
        raise ValueError('Invalid original GT annotation')
    return [x,y,x+w,y+h]


def caption(rec):
    # Preserve DeepSeek-VL2 RGB/T expressions verbatim, including original newlines.
    return str(rec[3])


def summary(rows, full_n, selected_n=None):
    n=len(rows);selected_n=full_n if selected_n is None else selected_n
    c50=sum(r['iou']>=.5 for r in rows);c70=sum(r['iou']>=.7 for r in rows)
    return dict(n=n,full_split_n=full_n,selected_n=selected_n,complete=n==full_n,
                selected_complete=n==selected_n,correct50=c50,correct70=c70,
                acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=sum(r['iou'] for r in rows)/max(n,1),
                invalid=sum(r['pred_xyxy'] is None for r in rows))


def verify_rows(rows, expected, path):
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        pred=row.get('pred_xyxy')
        if row.get('raw_answer')!=row.get('response'):
            raise ValueError(f'Cached raw response alias mismatch: {path}:{row["index"]}')
        if row.get('original_size') != [row['width'],row['height']]:
            raise ValueError(f'Cached original size mismatch: {path}:{row["index"]}')
        parsed=parse_grounded_box(row.get('response',''),row['width'],row['height'],row['caption'])
        if pred!=parsed:
            raise ValueError(f'Cached native DeepSeek-VL2 parser mismatch: {path}:{row["index"]}')
        prompt=task_prompt(row['caption'])
        if row.get('prompt')!=prompt or row.get('query')!=prompt:
            raise ValueError(f'Cached native prompt mismatch: {path}:{row["index"]}')
        if pred is not None and (len(pred)!=4 or not all(math.isfinite(float(v)) for v in pred) or pred[2]<=pred[0] or pred[3]<=pred[1]):
            raise ValueError(f'Invalid cached box: {path}:{row["index"]}')
        iou=box_iou_float32(pred,row['gt_xyxy']) if pred is not None else 0.0
        if not math.isfinite(row.get('iou',float('nan'))) or abs(iou-row['iou'])>1e-6:
            raise ValueError(f'Cached IoU mismatch: {path}:{row["index"]}')
def make_plans(args, check_headers=False):
    plans=[];annotations={};unique={}
    for ds in args.datasets:
        for sp in args.splits:
            ann=split_path(args.split_root,ds,sp)
            records=torch.load(ann,map_location='cpu',weights_only=False)
            total=len(records)
            selected=records if args.limit is None else records[:args.limit]
            expected=[dict(index=i,filename=str(r[0]),caption=caption(r),gt_xyxy=gt_box(r),input_modality='RGB+T') for i,r in enumerate(selected)]
            for row in expected:
                fn=row['filename']
                if fn not in unique:
                    rgb=resolve_image(args.data_root/'rgbtvg/rgbtvg-images/all/rgb'/fn,args.home)
                    thermal=resolve_image(args.data_root/'rgbtvg/rgbtvg-images/all/ir'/fn,args.home)
                    unique[fn]=(rgb,thermal)
            annotations[f'{ds}/{sp}']=sha256(ann)
            plans.append((ds,sp,selected,expected,total))
    modes=Counter();sizes=Counter()
    if check_headers:
        for fn,(rgb,thermal) in unique.items():
            with Image.open(rgb) as im: rgb_size=im.size
            with Image.open(thermal) as im: t_size,t_mode=im.size,im.mode
            if rgb_size!=t_size:
                raise ValueError(f'Paired dimensions differ for {fn}: RGB{rgb_size} vs T{t_size}; no silent warp')
            if t_mode not in ('L','RGB','RGBA'):
                raise ValueError(f'Unsupported original thermal mode: {t_mode}: {thermal}')
            modes[t_mode]+=1;sizes[str(rgb_size)]+=1
    return plans,annotations,unique,dict(thermal_modes=dict(modes),sizes=dict(sizes),unique_images=len(unique),headers_verified=check_headers)


def checkpoint_integrity(checkpoint):
    import subprocess
    checkpoint=Path(checkpoint)
    if checkpoint.resolve()!=(ROOT/'checkpoints/deepseek-vl2').resolve():
        raise ValueError('Expected canonical pinned DeepSeek-VL2 checkpoint')
    head=subprocess.check_output(['git','-C',str(ROOT/'vendor/DeepSeek-VL2'),'rev-parse','HEAD'],text=True).strip()
    if head!=REPO_COMMIT:raise ValueError('Unexpected official DeepSeek-VL2 commit')
    receipt=json.loads((checkpoint/'integrity_verified.json').read_text())
    provenance=json.loads((checkpoint/'download_provenance.json').read_text())
    for data in (receipt,provenance):
        if data.get('repo')!=MODEL_REPO or data.get('revision')!=WEIGHT_REVISION:
            raise ValueError('Unexpected official DeepSeek-VL2 checkpoint revision')
    weights=receipt['sha256']
    if len(weights)!=8 or set(json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())!=set(weights):
        raise ValueError('Expected eight original complete DeepSeek-VL2 shards')
    actual={}
    for name,expected in weights.items():
        actual[name]=sha256(checkpoint/name)
        if actual[name]!=expected:raise ValueError('Official DeepSeek-VL2 checksum mismatch: '+name)
    metadata={n:sha256(checkpoint/n) for n in ('config.json','processor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json')}
    print('Read-only official DeepSeek-VL2 eight-shard fresh SHA256 checks passed; no receipt rewritten',flush=True)
    return dict(repo=MODEL_REPO,revision=WEIGHT_REVISION,sha256=actual,metadata_sha256=metadata,source_commit=head,official_python_sha256=repo_digest())


def protocol(args,annotations):
    import importlib
    import inspect
    integrity=checkpoint_integrity(args.model)
    names=['evaluate_deepseekvl2_rgbt_zenith.py','deepseekvl2_rgbt_runtime_zenith.py',
        'deepseekvl2_rgbt_bootstrap_zenith.py','run_deepseekvl2_rgbt_parallel_zenith.py',
        'deepseekvl2_runtime.py','evaluate_deepseekvl2.py','evaluate_deepseekvl2_thermal_zenith.py',
        'rexseek_resume.py','verify_mllm_zero_shot.py']
    fingerprints={'scripts/'+n:sha256(ROOT/'scripts'/n) for n in names}
    for name in ('deepseekvl2_rgbt_zenith.sh','deepseekvl2.sh','deepseekvl2_t_zenith.sh'):
        fingerprints['scripts/custom_tasks/'+name]=sha256(ROOT/'scripts/custom_tasks'/name)
    versions={}
    for name in ('torch','torchvision','transformers','numpy','PIL'):
        module=importlib.import_module(name)
        versions[name]=dict(version=getattr(module,'__version__',None),file=str(Path(inspect.getfile(module)).resolve()))
    return dict(version=1,method='DeepSeek-VL2 current native REC RGB-T frozen feature sum',input_modality='RGB+T',
        fusion='same frozen native visual tower and projector separately encode original RGB and repeated-channel T; raw corresponding projected visual-token sum before native image assembly',
        fusion_operator='A+B',weights='same native BF16-loaded parameters with FP32 RoPE buffers; no new learned layer, averaging, dtype cast or dimension change',
        repository=MODEL_REPO,revision=WEIGHT_REVISION,integrity=integrity,source_sha256=fingerprints,
        precision='official serving BF16 parameter loading and device-only movement; FP32 RoPE inv_freq preserved; existing xFormers-to-SDPA adapter retained',
        thermal='stored uint8 first channel repeated3; no rescaling/windowing/pseudocolor',
        preprocessing='original paired geometry, unchanged native DeepSeek-VL2 global384+dynamic384tiles processor; paired metadata must agree',
        text=PROMPT,expression='verbatim case and whitespace',conversation='native User image/ref task followed by empty Assistant; system_prompt empty; force_batchify=True',
        prediction='CURRENT native parse_grounded_box first valid generated ref/det pair, no expression-verbatim requirement, no union or GT selection',
        coordinates='official integer truncation coord/999*original size; no extra clipping/unit guessing',
        generation=dict(max_new_tokens=512,do_sample=False,use_cache=True),
        single_modal_protocols={str(path.relative_to(ROOT)):sha256(path) for path in (ROOT/'runs/custom_official_rgb/deepseekvl2/full/protocol.json',ROOT/'runs/custom_official_t/deepseekvl2/full/protocol.json')},
        metrics='existing DeepSeek GT int(x,y,w,h) conversion; continuous float32 IoU>=0.5/>=0.7; invalid misses retained',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,seed=args.seed,runtime_versions=versions,
        seed_policy='torch.manual_seed(seed) once before model loading and deterministic generation, matching current single-modal evaluator',
        num_shards=args.num_shards,shard_id=args.shard_id,sharding='original sample index modulo num_shards inside every split',
        geometry='registered input pairs required, original dimensions checked; no warp or estimated registration',
        scope='benchmark RGB-T adaptation with frozen weights, not author-native RGB-T')


def merge_outputs(args):
    out=args.output
    lock=(out/'.merge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        protocols=[json.loads((out/'shards'/str(r)/'protocol.json').read_text()) for r in range(args.num_shards)]
        common={k:v for k,v in protocols[0].items() if k!='shard_id'}
        if common['num_shards']!=args.num_shards:
            raise ValueError('Merged shard count mismatch')
        if any(p.get('shard_id')!=r or {k:v for k,v in p.items() if k!='shard_id'}!=common for r,p in enumerate(protocols)):
            raise ValueError('Shard protocol mismatch; do not mix runs')
        plans,annotations,_,_=make_plans(args)
        current=protocol(args,annotations)
        if {k:v for k,v in current.items() if k!='shard_id'}!=common:
            raise ValueError('Merge invocation/source does not match completed shard protocols')
        all_metrics={};total=0
        for ds,sp,records,expected,full_n in plans:
            rows=[]
            for rank in range(args.num_shards):
                shard=out/'shards'/str(rank)
                complete=json.loads((shard/'complete.json').read_text())
                if not complete.get('selected_complete') or complete.get('protocol_sha256')!=sha256(shard/'protocol.json'):
                    raise ValueError(f'Shard {rank} missing verified completion')
                path=shard/ds/f'{sp}_predictions.jsonl'
                part=read_rows(path)
                owned=[r for r in expected if r['index']%args.num_shards==rank]
                verify_rows(part,owned,path)
                if len(part)!=len(owned):raise ValueError(f'Incomplete shard: {path}')
                rows.extend(part)
            rows.sort(key=lambda x:x['index'])
            verify_rows(rows,expected,out/ds/f'{sp}_predictions.jsonl')
            if len(rows)!=len(expected):raise ValueError(f'Missing/duplicate merged samples: {ds}/{sp}')
            path=out/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix('.jsonl.tmp')
            with temp.open('w',encoding='utf8') as stream:
                for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                stream.flush();os.fsync(stream.fileno())
            temp.replace(path)
            all_metrics.setdefault(ds,{})[sp]=dict(summary(rows,full_n,len(expected)),prediction_file=str(path))
            total+=len(rows)
        atomic_json(out/'protocol.json',dict(common,parallel_workers=args.num_shards,merge='exact original-index coverage/identity/protocol/IoU validation'))
        atomic_json(out/'metrics.json',all_metrics)
        atomic_json(out/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for x in all_metrics.values() for v in x.values()),records=total,workers=args.num_shards,protocol_sha256=sha256(out/'protocol.json')))
        print(f'DeepSeek-VL2 RGB-T merged {total} expressions across {len(plans)} splits; exact index coverage verified',flush=True)
        print(json.dumps(all_metrics,ensure_ascii=False,indent=2),flush=True)
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('DEEPSEEKVL2_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/deepseek-vl2')
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-id',type=int,default=0)
    p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--check-only',action='store_true');p.add_argument('--merge-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.num_shards<=0 or not 0<=args.shard_id<args.num_shards:p.error('invalid shard ownership')
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.splits))!=len(args.splits):p.error('Repeated datasets/splits forbidden')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):
        p.error('RGB-T must never write into RGB-only or T-only output roots')
    for path in (args.model,args.model/'integrity_verified.json',args.data_root,args.split_root):
        if not path.exists():raise FileNotFoundError(path)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.merge_only:return merge_outputs(args)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    target_device=torch.device(args.device)
    if target_device.type=='cuda' and not args.check_only:
        torch.cuda.set_device(target_device)
        if target_device.index is not None and torch.cuda.current_device()!=target_device.index:
            raise RuntimeError('DeepSeek-VL2 current CUDA device binding failed')
        print(f'DeepSeek-VL2 CUDA binding: requested={args.device} current=cuda:{torch.cuda.current_device()}',flush=True)
    torch.manual_seed(args.seed)
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images; RGB+T raw sum; BF16; shard {args.shard_id}/{args.num_shards}',flush=True)
    atomic_json(args.output/'paired_preflight.json',preflight)
    if args.check_only:return
    spec=protocol(args,annotations);spec_path=args.output/'protocol.json'
    if spec_path.exists():
        previous=json.loads(spec_path.read_text())
        if previous!=spec:
            raise ValueError('Protocol mismatch: '+', '.join(k for k in set(previous)|set(spec) if previous.get(k)!=spec.get(k)))
    else:atomic_json(spec_path,spec)
    predictor=None;metrics={};count=0
    for ds,sp,records,expected,full_n in plans:
        selected=[x for x in expected if x['index']%args.num_shards==args.shard_id]
        path=args.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        rows=read_rows(path,repair_tail=True);verify_rows(rows,selected,path)
        print(f'{ds}/{sp}: resuming shard {args.shard_id} {len(rows)}/{len(selected)}',flush=True)
        if len(rows)<len(selected) and predictor is None:
            from deepseekvl2_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device,ROOT)
            atomic_json(args.output/'loading_info.json',predictor.loading)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,current_cuda_device=torch.cuda.current_device(),precision='BF16 parameters with FP32 RoPE',fusion='A+B',shard=args.shard_id,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),parameters=sum(x.numel() for x in predictor.model.parameters()),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),cuda=torch.version.cuda))
            print('DeepSeek-VL2 RGB-T loaded: current native ref/det REC; frozen projected visual raw A+B; unchanged dynamic processor/greedy512',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in selected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im:image=im.convert('RGB')
                w,h=image.size
                thermal,mode=read_thermal(t_path)
                if (w,h)!=(thermal.shape[1],thermal.shape[0]):raise ValueError(f'Paired image size mismatch: {meta["filename"]}')
                if str(args.device).startswith('cuda'):torch.cuda.synchronize(args.device)
                t0=time.perf_counter()
                with torch.inference_mode():result=predictor(image,thermal,meta['caption'])
                if str(args.device).startswith('cuda'):torch.cuda.synchronize(args.device)
                elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy']
                iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.0
                fusion_audit=predictor.last_fusion_audit
                result=dict(result);result['raw_answer']=result['response'];result['prompt']=task_prompt(meta['caption'])
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B',shard_id=args.shard_id)
                append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(selected):
                    m=summary(rows,full_n,len(selected));print(f'{ds}/{sp} shard={args.shard_id} {len(rows)}/{len(selected)} global_index={meta["index"]} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(selected));count+=len(rows)
        atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=args.num_shards==1 and all(v['complete'] for x in metrics.values() for v in x.values()),records=count,shard_id=args.shard_id,num_shards=args.num_shards,protocol_sha256=sha256(spec_path)))
    print(f'DeepSeek-VL2 RGB-T shard complete: {args.shard_id}/{args.num_shards}; {count} rows',flush=True)


if __name__=='__main__':main()
