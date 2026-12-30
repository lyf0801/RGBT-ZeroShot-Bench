#!/usr/bin/env python3
"""Frozen RGB-T EGM via native SGLang; original REC prompt/sampling/parser."""
import argparse
import asyncio
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from egm_protocol import PROMPT_TEMPLATE, SAMPLING, parse_box, scale_bbox

DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
MODEL_REPO='nvidia/EGM-8B'
MODEL_REVISION='f5bc2e9d12386875c827b10ec7fe396e8215d6d6'
SOURCE_REVISION='cdadfdbb32740bfa0d41e6865201ae1462f09dd6'
RGB_RUN='runs/custom_official_rgb/egm8b/full'
IDENTITY_FIELDS=('index','filename','caption','gt_xyxy','input_modality')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()


def task_prompt(expression): return PROMPT_TEMPLATE.format(sent=expression)


def resolve_image(path,home):
    path=Path(path)
    if path.is_file(): return path
    if path.is_symlink():
        target=os.readlink(path)
        if target.startswith('../../'):
            relocated=home/target[len('../../'):]
            if relocated.is_file(): return relocated
    raise FileNotFoundError(path)


def read_thermal(path):
    with Image.open(path) as image:
        mode=image.mode
        array=np.asarray(image)
    if array.ndim==3: array=array[...,0]
    if array.ndim!=2 or array.dtype!=np.uint8:
        raise ValueError(f'Expected stored uint8 thermal first channel: {mode}/{array.dtype}/{array.shape}: {path}')
    return np.ascontiguousarray(np.repeat(array[...,None],3,axis=2)),mode


def gt_box(rec):
    x,y,w,h=map(int,rec[2])
    if w<=0 or h<=0: raise ValueError('Invalid source GT annotation')
    return [x,y,x+w,y+h]


def summary(rows,full_n,selected_n=None):
    n=len(rows); selected_n=full_n if selected_n is None else selected_n
    c50=sum(r['iou']>=.5 for r in rows);c70=sum(r['iou']>=.7 for r in rows)
    return dict(n=n,full_split_n=full_n,selected_n=selected_n,complete=n==full_n,
        selected_complete=n==selected_n,correct50=c50,correct70=c70,
        acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=sum(r['iou'] for r in rows)/max(n,1),
        invalid=sum(r['pred_xyxy'] is None for r in rows),length_stops=sum(r['finish_reason']=='length' for r in rows))


def verify_rows(rows,expected,path):
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        normalized,route=parse_box(row.get('raw_answer'))
        pred=scale_bbox(normalized,row['width'],row['height']) if normalized is not None else None
        if normalized!=row.get('normalized_box') or route!=row.get('parse_route') or pred!=row.get('pred_xyxy'):
            raise ValueError(f'Cached EGM native parser/remap mismatch: {path}:{row["index"]}')
        if row.get('prompt')!=task_prompt(row['caption']):
            raise ValueError(f'Cached author task mismatch: {path}:{row["index"]}')
        if pred is not None and (len(pred)!=4 or not all(math.isfinite(float(v)) for v in pred)):
            raise ValueError(f'Cached native mapped box invalid: {path}:{row["index"]}')
        iou=box_iou_float32(pred,row['gt_xyxy']) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(iou-row['iou'])>1e-6:
            raise ValueError(f'Cached EGM FP32 IoU mismatch: {path}:{row["index"]}')
        if 'finish_reason' not in row: raise ValueError(f'Cached finish reason missing: {path}:{row["index"]}')


def make_plans(args,check_headers=False):
    plans=[];annotations={};unique={}
    for ds in args.datasets:
        for sp in args.splits:
            ann=split_path(args.split_root,ds,sp)
            records=torch.load(ann,map_location='cpu',weights_only=False)
            total=len(records);selected=records if args.limit is None else records[:args.limit]
            expected=[dict(index=i,filename=str(r[0]),caption=str(r[3]),gt_xyxy=gt_box(r),input_modality='RGB+T') for i,r in enumerate(selected)]
            for row in expected:
                if not row['caption'].strip(): raise ValueError('Empty original expression')
                fn=row['filename']
                if fn not in unique:
                    unique[fn]=(resolve_image(args.data_root/'rgbtvg/rgbtvg-images/all/rgb'/fn,args.home),
                        resolve_image(args.data_root/'rgbtvg/rgbtvg-images/all/ir'/fn,args.home))
            annotations[f'{ds}/{sp}']=sha256(ann)
            plans.append((ds,sp,selected,expected,total))
    modes=Counter();sizes=Counter()
    if check_headers:
        for fn,(rgb,thermal) in unique.items():
            with Image.open(rgb) as im: rgb_size=im.size
            with Image.open(thermal) as im: t_size,t_mode=im.size,im.mode
            if rgb_size!=t_size: raise ValueError(f'Paired dimensions differ for {fn}: RGB{rgb_size} T{t_size}; no silent warp')
            if t_mode not in ('L','RGB','RGBA'): raise ValueError(f'Unsupported thermal storage mode {t_mode}: {thermal}')
            modes[t_mode]+=1;sizes[str(rgb_size)]+=1
    return plans,annotations,unique,dict(thermal_modes=dict(modes),sizes=dict(sizes),unique_images=len(unique),headers_verified=check_headers)


def checkpoint_integrity(checkpoint):
    import subprocess
    checkpoint=Path(checkpoint)
    if checkpoint.resolve()!=(ROOT/'checkpoints/egm-8b').resolve(): raise ValueError('Expected canonical pinned EGM checkpoint')
    head=subprocess.check_output(['git','-C',str(ROOT/'vendor/EGM'),'rev-parse','HEAD'],text=True).strip()
    if head!=SOURCE_REVISION: raise ValueError('Unexpected official EGM source revision: '+head)
    receipt=json.loads((checkpoint/'integrity_verified.json').read_text())
    if receipt.get('repo')!=MODEL_REPO or receipt.get('revision')!=MODEL_REVISION: raise ValueError('Unexpected EGM weight revision')
    expected=set(json.loads((checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if len(expected)!=4 or not expected.issubset(receipt['sha256']): raise ValueError('Expected four complete EGM shards')
    actual={}
    for name,digest in receipt['sha256'].items():
        actual[name]=sha256(checkpoint/name)
        if actual[name]!=digest: raise ValueError('Official EGM checksum mismatch: '+name)
    metadata={n:sha256(checkpoint/n) for n in ('config.json','preprocessor_config.json','tokenizer_config.json','model.safetensors.index.json','chat_template.jinja')}
    print('Read-only official EGM four-shard fresh SHA256 verification passed; no receipt rewritten',flush=True)
    return dict(repo=MODEL_REPO,revision=MODEL_REVISION,sha256=actual,metadata_sha256=metadata,source_commit=head)


def native_engine_sources():
    import importlib.util
    package=importlib.util.find_spec('sglang')
    if package is None or not package.submodule_search_locations: raise ImportError('Native SGLang package not found')
    folder=Path(next(iter(package.submodule_search_locations)))
    names=('srt/models/qwen3_vl.py','srt/multimodal/processors/qwen_vl.py',
        'srt/multimodal/processors/base_processor.py','srt/managers/mm_utils.py',
        'srt/managers/schedule_batch.py','srt/configs/model_config.py','srt/utils/common.py',
        'launch_server.py','srt/server_args.py')
    return {'sglang/'+name:sha256(folder/name) for name in names}


def protocol(args,annotations):
    integrity=checkpoint_integrity(args.model)
    names=['evaluate_egm_rgbt_zenith.py','egm_rgbt_runtime_zenith.py','egm_rgbt_bootstrap_zenith.py',
        'run_egm_rgbt_parallel_zenith.py','evaluate_egm.py','evaluate_egm_thermal_zenith.py','egm_protocol.py',
        'rexseek_resume.py','verify_mllm_zero_shot.py']
    fingerprints={'scripts/'+n:sha256(ROOT/'scripts'/n) for n in names}
    for name in ('egm8b_rgbt_zenith.sh','egm8b.sh','egm8b_t_zenith.sh'):
        fingerprints['scripts/custom_tasks/'+name]=sha256(ROOT/'scripts/custom_tasks'/name)
    for name in ('sglang_infer.py','sglang_infer.sh'):
        fingerprints['vendor/EGM/verl/scripts/'+name]=sha256(ROOT/'vendor/EGM/verl/scripts'/name)
    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','transformers','sglang','openai','numpy','Pillow')}
    if versions['sglang']!='0.5.5': raise ValueError('Retain original SGLang0.5.5 environment')
    return dict(version=1,method='EGM-8B native SGLang REC with project frozen RGB-T feature sum',input_modality='RGB+T',
        fusion='same frozen native visual tower, main merger and deepstack mergers separately encode original RGB and repeated-channel T; elementwise raw sum before native language consumption',
        fusion_operator='A+B',weights='original frozen weights; no new learned layer, averaging or dimension change',
        repository=MODEL_REPO,revision=MODEL_REVISION,integrity=integrity,source_sha256=fingerprints,
        native_engine_source_sha256=native_engine_sources(),
        thermal='stored uint8 first channel repeated3; no rescaling/windowing/pseudocolor',
        preprocessing='original paired geometry, native SGLang/Qwen3VL processor unchanged; paired metadata must agree',
        text=PROMPT_TEMPLATE,expression='verbatim case and whitespace',chat_template_sha256=sha256(args.model/'chat_template.jinja'),
        prediction='unchanged official parser: first bbox_2d; else first numeric quad; else last four numbers; no union or GT choice',
        coordinates='official EGM 0..1000 mapping to original image size; native rounding/clipping retained',
        generation=dict(**SAMPLING,max_tokens=args.max_tokens),concurrency=args.concurrency,
        native_engine=dict(sglang='0.5.5',dtype='auto',dp_size=1,tp_size=1,mem_fraction_static=.8,random_seed=args.seed,cuda_graph_max_bs=16),
        single_modal_protocols={str(path.relative_to(ROOT)):sha256(path) for path in (ROOT/RGB_RUN/'protocol.json',ROOT/'runs/custom_official_t/egm8b/full/protocol.json')},
        metrics='existing EGM int GT xywh to xyxy; continuous FP32 IoU >=.5/ >=.7, invalid misses',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,seed=args.seed,runtime_versions=versions,
        num_shards=args.num_shards,shard_id=args.shard_id,sharding='original sample index modulo num_shards inside EVERY split',
        scope='benchmark feature sum with frozen weights; not author-native RGB-T')


def merge_outputs(args):
    out=args.output
    lock=(out/'.merge.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        protocols=[json.loads((out/'shards'/str(r)/'protocol.json').read_text()) for r in range(args.num_shards)]
        common={k:v for k,v in protocols[0].items() if k!='shard_id'}
        if common['num_shards']!=args.num_shards: raise ValueError('Merged shard count mismatch')
        if any(p.get('shard_id')!=r or {k:v for k,v in p.items() if k!='shard_id'}!=common for r,p in enumerate(protocols)):
            raise ValueError('Shard protocol mismatch; cannot mix runs')
        plans,annotations,_,_=make_plans(args)
        current=protocol(args,annotations)
        if {k:v for k,v in current.items() if k!='shard_id'}!=common: raise ValueError('Merge invocation/source differs from completed shards')
        all_metrics={};total=0
        for ds,sp,records,expected,full_n in plans:
            rows=[]
            for rank in range(args.num_shards):
                shard=out/'shards'/str(rank)
                complete=json.loads((shard/'complete.json').read_text())
                if not complete.get('selected_complete') or complete.get('protocol_sha256')!=sha256(shard/'protocol.json'): raise ValueError(f'Shard {rank} missing verified completion')
                path=shard/ds/f'{sp}_predictions.jsonl'
                part=read_rows(path);owned=[r for r in expected if r['index']%args.num_shards==rank]
                verify_rows(part,owned,path)
                if len(part)!=len(owned): raise ValueError('Incomplete shard: '+str(path))
                rows.extend(part)
            rows.sort(key=lambda r:r['index'])
            verify_rows(rows,expected,out/ds/f'{sp}_predictions.jsonl')
            if len(rows)!=len(expected): raise ValueError(f'Missing/duplicate merged samples: {ds}/{sp}')
            path=out/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.jsonl.tmp')
            with tmp.open('w',encoding='utf8') as stream:
                for row in rows: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                stream.flush();os.fsync(stream.fileno())
            tmp.replace(path)
            all_metrics.setdefault(ds,{})[sp]=dict(summary(rows,full_n,len(expected)),prediction_file=str(path));total+=len(rows)
        atomic_json(out/'protocol.json',dict(common,parallel_workers=args.num_shards,merge='exact original-index coverage/identity/protocol/FP32IoU validation'))
        atomic_json(out/'metrics.json',all_metrics)
        atomic_json(out/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for x in all_metrics.values() for v in x.values()),records=total,workers=args.num_shards,protocol_sha256=sha256(out/'protocol.json')))
        print(f'EGM RGB-T merged {total} expressions across {len(plans)} splits; exact index coverage verified',flush=True)
        print(json.dumps(all_metrics,ensure_ascii=False,indent=2),flush=True)
    finally: lock.close()


async def run(args):
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    predictor=None
    try:
        plans,annotations,paths,preflight=make_plans(args,check_headers=True)
        print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images; shard {args.shard_id}/{args.num_shards}',flush=True)
        atomic_json(args.output/'paired_preflight.json',preflight)
        if args.check_only: return
        spec=protocol(args,annotations);spec_path=args.output/'protocol.json'
        if spec_path.exists():
            previous=json.loads(spec_path.read_text())
            if previous!=spec: raise ValueError('Protocol mismatch: '+', '.join(k for k in set(previous)|set(spec) if previous.get(k)!=spec.get(k)))
        else: atomic_json(spec_path,spec)
        metrics={};count=0
        for ds,sp,records,expected,full_n in plans:
            selected=[r for r in expected if r['index']%args.num_shards==args.shard_id]
            path=args.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            rows=read_rows(path,repair_tail=True);verify_rows(rows,selected,path)
            print(f'{ds}/{sp}: resuming shard {args.shard_id} {len(rows)}/{len(selected)}',flush=True)
            if len(rows)<len(selected) and predictor is None:
                from egm_rgbt_runtime_zenith import Runtime
                predictor=Runtime(args.model,args.device,root=ROOT,output=args.output,seed=args.seed,timeout=args.timeout)
                await predictor.__aenter__()
                atomic_json(args.output/'loading_info.json',predictor.loading)
                print('EGM RGB-T native SGLang service ready: official REC and concurrency16; raw main/deepstack visual A+B',flush=True)
            started=time.perf_counter()
            with path.open('a',encoding='utf8') as stream:
                for start in range(len(rows),len(selected),args.concurrency):
                    wave=selected[start:start+args.concurrency];prepared=[]
                    for meta in wave:
                        rgb_path,t_path=paths[meta['filename']]
                        with Image.open(rgb_path) as im:
                            image=im.convert('RGB');w,h=image.size
                            rgb_hash=hashlib.sha256(np.asarray(image).tobytes()).hexdigest()
                        thermal,mode=read_thermal(t_path)
                        if (w,h)!=(thermal.shape[1],thermal.shape[0]): raise ValueError('Paired original dimensions mismatch')
                        prepared.append(dict(rgb_path=rgb_path,thermal=thermal,caption=meta['caption'],width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=rgb_hash,thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest()))
                    results=await predictor.infer_many([(r['rgb_path'],r['thermal'],r['caption']) for r in prepared],max_tokens=args.max_tokens)
                    if len(results)!=len(wave): raise ValueError('Native service returned wrong response count')
                    for meta,inputs,result in zip(wave,prepared,results):
                        result=dict(result)
                        normalized,route=parse_box(result.get('raw_answer'))
                        if normalized!=result.get('normalized_box') or route!=result.get('parse_route'): raise ValueError('Runtime/native parser mismatch')
                        pred=scale_bbox(normalized,inputs['width'],inputs['height']) if normalized is not None else None
                        iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.
                        row=dict(meta,**result,width=inputs['width'],height=inputs['height'],pred_xyxy=pred,iou=iou,prompt=task_prompt(meta['caption']),thermal_mode=inputs['thermal_mode'],rgb_pixels_sha256=inputs['rgb_pixels_sha256'],thermal_pixels_sha256=inputs['thermal_pixels_sha256'],fusion='A+B',shard_id=args.shard_id)
                        append_row(stream,row);rows.append(row)
                        if len(rows)==1 and getattr(predictor,'last_fusion_audit',None) is not None: atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                        if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(selected):
                            m=summary(rows,full_n,len(selected));print(f'{ds}/{sp} shard={args.shard_id} {len(rows)}/{len(selected)} global_index={meta["index"]} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} length_stops={m["length_stops"]} elapsed={time.perf_counter()-started:.1f}s',flush=True)
            metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(selected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
        atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=args.num_shards==1 and all(v['complete'] for x in metrics.values() for v in x.values()),records=count,shard_id=args.shard_id,num_shards=args.num_shards,protocol_sha256=sha256(spec_path)))
        print(f'EGM RGB-T shard complete: {args.shard_id}/{args.num_shards}; {count} rows',flush=True)
    finally:
        if predictor is not None: await predictor.__aexit__(None,None,None)
        lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('EGM_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/egm-8b')
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-id',type=int,default=0)
    p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--concurrency',type=int,default=16);p.add_argument('--max-tokens',type=int,default=4096);p.add_argument('--timeout',type=float,default=900)
    p.add_argument('--check-only',action='store_true');p.add_argument('--merge-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.num_shards<=0 or not 0<=args.shard_id<args.num_shards: p.error('Invalid shard ownership')
    if args.limit is not None and args.limit<=0: p.error('--limit must be positive')
    if min(args.log_interval,args.concurrency,args.max_tokens,args.timeout)<=0: p.error('Positive limits/timeouts required')
    if args.seed!=42: p.error('Preserve original EGM serving seed42')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.splits))!=len(args.splits): p.error('Repeated datasets/splits forbidden')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ('custom_official_rgb','custom_official_t')): p.error('RGB-T cannot write into single-modal result roots')
    for path in (args.model,args.model/'integrity_verified.json',args.data_root,args.split_root):
        if not path.exists(): raise FileNotFoundError(path)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.merge_only: return merge_outputs(args)
    target=torch.device(args.device)
    if target.type=='cuda' and not args.check_only:
        torch.cuda.set_device(target)
        print(f'EGM RGB-T evaluator binding: requested={args.device} current=cuda:{torch.cuda.current_device()}; native server binds same logical GPU',flush=True)
    asyncio.run(run(args))


if __name__=='__main__': main()
