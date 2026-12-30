#!/usr/bin/env python3
"""DeepEyes RGB-T: latest project unified REC and frozen native Qwen2.5 visual raw sum."""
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
from rec_prompts_and_boxes import TASK_TEMPLATE as PROMPT, json_boxes as parse_boxes, task_prompt
MODEL_REPO = 'ChenShawn/DeepEyes-7B'
MODEL_REVISION = '3b31e4b342592d14cb12bb8434a6ea55e9cd78c8'
IDENTITY_FIELDS = ('index','filename','caption','gt_xyxy','input_modality','sample_seed')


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
    x,y,w,h = map(float,rec[2])
    if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:
        raise ValueError('Invalid original GT annotation')
    return [x,y,x+w,y+h]


def seed_for(dataset,split,index,expression,base_seed=2026):
    value=json.dumps([base_seed,'deepeyes',dataset,split,index,expression],ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4],'big')


def caption(rec):
    # Preserve DeepEyes RGB/T expressions verbatim, including original newlines.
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
        size=row.get('processed_size')
        if not isinstance(size,list) or len(size)!=2 or any(not isinstance(v,int) or v<=0 for v in size):
            raise ValueError(f'Cached native processed size invalid: {path}:{row["index"]}')
        if row.get('original_size') != [row['width'],row['height']]:
            raise ValueError(f'Cached original size mismatch: {path}:{row["index"]}')
        parsed=parse_boxes(row.get('response',''),row['width'],row['height'],*size)
        if any(row.get(k)!=v for k,v in parsed.items()):
            raise ValueError(f'Cached native DeepEyes parser mismatch: {path}:{row["index"]}')
        prompt=task_prompt(row['caption'])
        if row.get('prompt')!=prompt or row.get('query')!=prompt:
            raise ValueError(f'Cached author prompt mismatch: {path}:{row["index"]}')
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
            expected=[dict(index=i,filename=str(r[0]),caption=caption(r),gt_xyxy=gt_box(r),input_modality='RGB+T',sample_seed=seed_for(ds,sp,i,caption(r),args.seed)) for i,r in enumerate(selected)]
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
    """Fresh read-only official LFS/Git-blob checks; never modify native receipts."""
    from deepeyes_integrity_zenith import WEIGHTS
    checkpoint=Path(checkpoint)
    expected_path=ROOT/'checkpoints/deepeyes-7b'
    if checkpoint.resolve()!=expected_path.resolve():
        raise ValueError('Expected the existing canonical official DeepEyes checkpoint')
    source=ROOT/'configs/references/deepeyes/official_repository_files.json'
    spec=json.loads(source.read_text())
    provenance_path=checkpoint/'download_provenance.json'
    provenance=json.loads(provenance_path.read_text())
    expected=dict(repo=MODEL_REPO,revision=MODEL_REVISION)
    if any(spec.get(k)!=v or provenance.get(k)!=v for k,v in expected.items()):
        raise ValueError('Unexpected pinned official DeepEyes provenance')
    files=[x for x in spec['files'] if x['rfilename']!='.gitattributes']
    weights={x['rfilename']:x['lfs']['sha256'] for x in files if x['rfilename'] in WEIGHTS}
    if weights!=WEIGHTS:raise ValueError('Pinned official DeepEyes four-shard SHA256 changed')
    index=json.loads((checkpoint/'model.safetensors.index.json').read_text())
    if set(index['weight_map'].values())!=set(WEIGHTS):
        raise ValueError('DeepEyes native index does not cover exactly four original shards')
    actual={}
    for entry in files:
        name=entry['rfilename'];path=checkpoint/name
        if path.stat().st_size!=entry['size']:raise ValueError(f'Official DeepEyes size mismatch: {name}')
        actual[name]=sha256(path)
        if entry.get('lfs'):
            if actual[name]!=entry['lfs']['sha256']:raise ValueError(f'Official DeepEyes SHA256 mismatch: {name}')
        else:
            blob=path.read_bytes()
            if hashlib.sha1(('blob '+str(len(blob))).encode()+bytes([0])+blob).hexdigest()!=entry['blobId']:
                raise ValueError(f'Official DeepEyes Git blob mismatch: {name}')
    config=json.loads((checkpoint/'config.json').read_text())
    vision=config.get('vision_config',{})
    if config.get('architectures')!=['Qwen2_5_VLForConditionalGeneration'] or config.get('torch_dtype')!='bfloat16' or vision.get('in_channels')!=3 or vision.get('patch_size')!=14 or vision.get('spatial_merge_size')!=2:
        raise ValueError('Unexpected native DeepEyes Qwen2.5-VL configuration')
    print('Read-only official DeepEyes assets passed: fresh four-shard SHA256 and all native Git blobs; no receipt rewritten',flush=True)
    return dict(**expected,official_spec_sha256=sha256(source),provenance_sha256=sha256(provenance_path),actual_asset_sha256=actual,
                config=config,preprocessor_config=json.loads((checkpoint/'preprocessor_config.json').read_text()),
                generation_config=json.loads((checkpoint/'generation_config.json').read_text()))


def protocol(args, annotations):
    import importlib
    import inspect
    integrity=checkpoint_integrity(args.model)
    names=['evaluate_deepeyes_rgbt_zenith.py','deepeyes_rgbt_runtime_zenith.py',
        'deepeyes_rgbt_bootstrap_zenith.py','run_deepeyes_rgbt_parallel_zenith.py',
        'deepeyes_runtime.py','rec_prompts_and_boxes.py','rec_evaluation.py','evaluate_deepeyes.py',
        'rec_bootstrap.py','deepeyes_integrity_zenith.py',
        'rexseek_resume.py','verify_mllm_zero_shot.py']
    fingerprints={'scripts/'+name:sha256(ROOT/'scripts'/name) for name in names}
    for name in ('deepeyes_rgbt_zenith.sh','deepeyes_zenith.sh','deepeyes_t_zenith.sh','rec_common.sh'):
        fingerprints['scripts/custom_tasks/'+name]=sha256(ROOT/'scripts/custom_tasks'/name)
    modules=('torch','torchvision','transformers','numpy','PIL','flash_attn',
        'transformers.models.qwen2_5_vl.modeling_qwen2_5_vl',
        'transformers.models.qwen2_5_vl.processing_qwen2_5_vl',
        'transformers.models.qwen2_vl.image_processing_qwen2_vl')
    versions={};native_sources={}
    for name in modules:
        module=importlib.import_module(name);file=Path(inspect.getfile(module)).resolve()
        versions[name]=dict(version=getattr(module,'__version__',None),file=str(file))
        if 'transformers.models.' in name:native_sources[name]=dict(file=str(file),sha256=sha256(file))
    return dict(version=1,method='DeepEyes-7B latest project unified REC RGB-T frozen feature sum',input_modality='RGB+T',
        fusion='same frozen native Qwen2.5-VL visual tower and patch merger encode RGB/T separately; raw corresponding merged visual-token sum before native language image-slot insertion',
        fusion_operator='A+B',weights='same native BF16 frozen parameters; no trainable layer, averaging, changed dimensions or extra visual tokens',
        repository=MODEL_REPO,revision=MODEL_REVISION,integrity=integrity,source_sha256=fingerprints,native_sources=native_sources,
        precision='native BF16 auto model with FlashAttention2; no quantization or offload',
        thermal='stored uint8 first channel repeated 3x; no equalization/windowing/pseudocolor',
        preprocessing='original paired geometry; independent unchanged native AutoProcessor(use_fast=False); no external resize or patch utility',
        text=PROMPT,expression='verbatim case and whitespace',conversation='native checkpoint processor multimodal chat_template.json; one user text plus one image slot; no custom system',
        prediction='LATEST aligned strict unique JSON bbox_2d or bbox; multiple/invalid/tool results invalid; no first-box fallback, union or GT selection',
        coordinates='xyxy processed-image pixels inverse-mapped with native image_grid_thw*patch_size to original image; benchmark adaptation of the Qwen2.5-VL framework, not a DeepEyes-published REC contract',
        generation=dict(max_new_tokens=1024,do_sample=False,num_beams=1,use_cache=True),
        sample_seed='current aligned semantics: first4 SHA256 bytes big-endian of json.dumps([seed,deepeyes,dataset,split,index,verbatim_caption], ensure_ascii=False); torch.manual_seed and torch.cuda.manual_seed before native generation',
        aligned_protocols={str(path.relative_to(ROOT)):sha256(path) for path in (ROOT/'runs/custom_official_rgb/deepeyes/full/protocol.json',ROOT/'runs/custom_official_t/deepeyes/full/protocol.json')},
        metrics='original float GT xywh to xyxy; continuous float32 IoU >=0.5/>=0.7; invalid predictions remain denominator',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,seed=args.seed,runtime_versions=versions,
        num_shards=args.num_shards,shard_id=args.shard_id,sharding='original sample index modulo num_shards inside every split',
        geometry='dataset pairs must already be spatially registered; original dimensions checked, registration not estimated',
        scope='project frozen zero-shot RGB-T feature-fusion adapter based on latest aligned RGB/T; not an author-native RGB-T release')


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
        print(f'DeepEyes RGB-T merged {total} expressions across {len(plans)} splits; exact index coverage verified',flush=True)
        print(json.dumps(all_metrics,ensure_ascii=False,indent=2),flush=True)
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('DEEPEYES_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/deepeyes-7b')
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
            raise RuntimeError('DeepEyes current CUDA device binding failed')
        print(f'DeepEyes CUDA binding: requested={args.device} current=cuda:{torch.cuda.current_device()}',flush=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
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
            from deepeyes_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device,ROOT)
            atomic_json(args.output/'loading_info.json',predictor.loading)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,current_cuda_device=torch.cuda.current_device(),precision='BF16',fusion='A+B',shard=args.shard_id,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),parameters=sum(x.numel() for x in predictor.model.parameters()),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),cuda=torch.version.cuda))
            print('DeepEyes RGB-T loaded: latest unified REC; frozen BF16 native visual+merger raw A+B; unchanged processor/greedy1024',flush=True)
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
                sample_seed=seed_for(ds,sp,meta['index'],meta['caption'],args.seed)
                torch.manual_seed(sample_seed);torch.cuda.manual_seed(sample_seed)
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
    print(f'DeepEyes RGB-T shard complete: {args.shard_id}/{args.num_shards}; {count} rows',flush=True)


if __name__=='__main__':main()
