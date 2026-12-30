#!/usr/bin/env python3
"""Artemis RGB-T: shared frozen BF16 vision weights twice, raw post-merger token sum."""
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
REVISION = '9e498d4a34f9c477df15f1714f4ec6f6c6e3d8fd'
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
    return [x,y,x+w,y+h]


def caption(rec):
    # Preserve Artemis RGB/T expressions verbatim, including original newlines.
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


def protocol(args, annotations):
    import importlib.metadata
    import qwen_vl_utils.vision_process as vp
    paths = [ROOT/'scripts/evaluate_artemis_rgbt_zenith.py',ROOT/'scripts/artemis_rgbt_runtime_zenith.py',
             ROOT/'scripts/artemis_rgbt_bootstrap_zenith.py',ROOT/'scripts/artemis_runtime_zenith.py',
             ROOT/'vendor/Artemis_zenith/infer_artemis.py',ROOT/'scripts/rexseek_resume.py',
             ROOT/'scripts/verify_mllm_zero_shot.py',Path(vp.__file__),
             ROOT/'.venvs/egm/lib/python3.12/site-packages/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py']
    fingerprints={str(p.relative_to(ROOT)):sha256(p) for p in paths}
    integrity=json.loads((args.model/'integrity_verified.json').read_text())
    if integrity.get('repo')!='wayneicloud/Artemis-3B' or integrity.get('revision')!=REVISION:
        raise ValueError('Artemis checkpoint does not match pinned official repository/revision')
    weight_shas={p.name:sha256(p) for p in sorted(args.model.glob('*.safetensors'))}
    if not weight_shas or any(integrity.get('sha256',{}).get(k)!=v for k,v in weight_shas.items()):
        raise ValueError('Artemis actual weight SHA256 differs from verified official checkpoint')
    return dict(version=1,method='Artemis-3B RGB-T frozen feature sum',input_modality='RGB+T',
        fusion='raw elementwise RGB_get_image_features[i] + T_get_image_features[i] after native vision merger; before language mixing',
        fusion_operator='A+B',weights='same frozen Qwen2.5-VL vision/merger module; eval/no gradients; no new learned module/dimension changes',
        repository='wayneicloud/Artemis-3B',revision=REVISION,weight_sha256=weight_shas,
        checkpoint_assets_sha256={p.name:sha256(p) for p in sorted(args.model.iterdir()) if p.suffix=='.json'},
        source_sha256=fingerprints,
        precision='official BF16 FlashAttention2, unchanged existing Artemis runtime',
        thermal='stored uint8 first channel repeated 3x; no equalization/windowing/pseudocolor',
        preprocessing='original equal-size registered pair; each native processor; equal grid/tokens/image-placeholder metadata required; no external resize',
        processor=dict(use_fast=True,min_pixels=56*56,max_pixels=14*14*4*1280),
        text='verbatim referring expression -> exact official build_prompt(expression,grounding)',
        prediction='unchanged final <answer> parser, first valid box in response order; never GT or box union',
        coordinates='native processed-image xyxy pixels; grid_thw spatial dims times patch14; inverse scale to original RGB/T size',
        generation=dict(do_sample=False,max_new_tokens=1024,use_cache=True),
        metrics='existing Artemis integer GT xywh to xyxy; continuous float32 IoU >=0.5/>=0.7; invalid misses',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,seed=args.seed,
        runtime_versions={name:importlib.metadata.version(name) for name in ('torch','transformers','flash-attn')},
        num_shards=args.num_shards,shard_id=args.shard_id,
        sharding='original sample index modulo num_shards inside every split',
        geometry='dataset pairs must already be spatially registered; original size and native grids checked, registration not estimated')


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
        print(f'Artemis RGB-T merged {total} expressions across {len(plans)} splits; exact index coverage verified',flush=True)
        print(json.dumps(all_metrics,ensure_ascii=False,indent=2),flush=True)
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('ZENITH_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/artemis-3b')
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-id',type=int,default=0)
    p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--seed',type=int,default=20261115)
    p.add_argument('--check-only',action='store_true');p.add_argument('--merge-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.num_shards<=0 or not 0<=args.shard_id<args.num_shards:p.error('invalid shard ownership')
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):
        p.error('RGB-T must never write into RGB-only or T-only output roots')
    for path in (args.model,args.model/'integrity_verified.json',args.data_root,args.split_root):
        if not path.exists():raise FileNotFoundError(path)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.merge_only:return merge_outputs(args)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images; RGB+T raw sum; BF16 FA2; shard {args.shard_id}/{args.num_shards}',flush=True)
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
            from artemis_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device,ROOT)
            atomic_json(args.output/'loading_info.json',predictor.loading)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,precision='BF16',attention='flash_attention_2',fusion='A+B',shard=args.shard_id,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),parameters=sum(x.numel() for x in predictor.model.parameters()),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),cuda=torch.version.cuda))
            print('Artemis RGB-T loaded: frozen BF16/FA2 vision+merger twice, raw token sum, original author REC prompt and language decode once',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in selected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im: w,h=im.size
                thermal,mode=read_thermal(t_path)
                if (w,h)!=(thermal.shape[1],thermal.shape[0]):raise ValueError(f'Paired image size mismatch: {meta["filename"]}')
                if str(args.device).startswith('cuda'):torch.cuda.synchronize(args.device)
                t0=time.perf_counter()
                with torch.inference_mode():result=predictor(rgb_path,thermal,meta['caption'])
                if str(args.device).startswith('cuda'):torch.cuda.synchronize(args.device)
                elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy'];error=result.get('parse_error')
                iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.0
                result=dict(result);fusion_audit=result.pop('fusion_audit',predictor.last_fusion_audit)
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,predictor_seconds=elapsed,fusion='A+B',shard_id=args.shard_id)
                append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(selected):
                    m=summary(rows,full_n,len(selected));print(f'{ds}/{sp} shard={args.shard_id} {len(rows)}/{len(selected)} global_index={meta["index"]} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(selected));count+=len(rows)
        atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=args.num_shards==1 and all(v['complete'] for x in metrics.values() for v in x.values()),records=count,shard_id=args.shard_id,num_shards=args.num_shards,protocol_sha256=sha256(spec_path)))
    print(f'Artemis RGB-T shard complete: {args.shard_id}/{args.num_shards}; {count} rows',flush=True)


if __name__=='__main__':main()
