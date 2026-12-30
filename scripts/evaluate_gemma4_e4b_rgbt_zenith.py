#!/usr/bin/env python3
"""Gemma4-E4B-it single-GPU frozen native RGB-T visual feature A+B."""
import argparse
from collections import Counter
import fcntl,hashlib,importlib.metadata,json,math,os,random,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row,atomic_json,read_rows,validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from gemma4_runtime_zenith import PROMPT,CHAT,DECODE,parse_boxes,sample_seed
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
IDENTITY_FIELDS=('index','filename','caption','gt_xyxy','input_modality')
def caption(rec):return str(rec[3])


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

def summary(rows, full_n, selected_n=None):
    n=len(rows);selected_n=full_n if selected_n is None else selected_n
    c50=sum(r['iou']>=.5 for r in rows);c70=sum(r['iou']>=.7 for r in rows)
    return dict(n=n,full_split_n=full_n,selected_n=selected_n,complete=n==full_n,
                selected_complete=n==selected_n,correct50=c50,correct70=c70,
                acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=sum(r['iou'] for r in rows)/max(n,1),
                invalid=sum(r['pred_xyxy'] is None for r in rows))

def verify_rows(rows,expected,path):
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        if row.get('query')!=PROMPT.format(expression=row['caption']):raise ValueError('Cached query mismatch')
        parsed=parse_boxes(row['response'],row['width'],row['height'])
        if any(row.get(k)!=v for k,v in parsed.items()):raise ValueError('Cached native first-box parser mismatch')
        pred=row['pred_xyxy'];score=box_iou_float32(pred,row['gt_xyxy']) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU mismatch')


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

def protocol(args,annotations):
    from gemma4_integrity_zenith import SPECS, verify_single_image_sources
    spec=SPECS['gemma4_e4b']
    official_path=ROOT/'configs/references/gemma4_e4b/official_repository_files.json'
    official=json.loads(official_path.read_text())
    if any(official[k]!=spec[k] for k in ('repo','revision')):raise ValueError('Checkpoint provenance mismatch')
    hashes={}
    suffixes=('.safetensors','.json','.py','.txt','.model','.bin','.pth','.jinja')
    for f in official['files']:
        n=f['rfilename']
        if '/' in n or not n.endswith(suffixes) or n=='training_args.bin':continue
        p=args.model/n
        if p.stat().st_size!=f['size']:raise ValueError('Official asset size mismatch: '+n)
        hashes[n]=sha256(p)
        if f.get('lfs'):
            if hashes[n]!=f['lfs']['sha256']:raise ValueError('Official LFS checksum mismatch: '+n)
        else:
            data=p.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=f['blobId']:raise ValueError('Official Git checksum mismatch: '+n)
    names=['scripts/evaluate_gemma4_e4b_rgbt_zenith.py','scripts/gemma4_e4b_rgbt_runtime_zenith.py','scripts/gemma4_e4b_rgbt_bootstrap_zenith.py','scripts/custom_tasks/gemma4_e4b_rgbt_zenith.sh','scripts/gemma4_runtime_zenith.py','scripts/gemma4_bootstrap_zenith.py','scripts/gemma4_integrity_zenith.py','scripts/evaluate_gemma4_zenith.py','scripts/evaluate_gemma4_thermal_zenith.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','.venvs/gemma4_zenith/runtime/transformers/models/gemma4/modeling_gemma4.py','.venvs/gemma4_zenith/runtime/transformers/models/gemma4/processing_gemma4.py']
    single=[ROOT/'runs/custom_official_rgb/gemma4_e4b/full/shards/0/protocol.json',ROOT/'runs/custom_official_t/gemma4_e4b/full/protocol.json']
    for p in single:
        old=json.loads(p.read_text())
        if old['prompt']!=PROMPT or old['chat_template_arguments']!=CHAT or old['decoding_overrides']!=DECODE:raise ValueError('Current task/generation differs from saved singlemodal evidence')
        verify_single_image_sources(ROOT, old['source_sha256'])
    return dict(version=1,model=spec['repo'],revision=spec['revision'],input_modality='RGB+T',fusion_operator='A+B',fusion='complete shared native vision_tower and embed_vision packed outputs raw sum before native language image-slot scatter; native text/PLI pipeline once',position_policy='native paired image_position_ids/padding equal; complete visual positional contributions retained in each branch',weights_sha256=hashes,official_manifest_sha256=sha256(official_path),source_sha256={n:sha256(ROOT/n) for n in names},single_modal_protocol_sha256={str(p.relative_to(ROOT)):sha256(p) for p in single},precision='native dtype auto BF16; default native attention; no quantization',thermal='original stored uint8 first channel repeated3',preprocessing='unchanged native AutoProcessor on each original image; patch positions and token counts must agree',prompt=PROMPT,chat=CHAT,generation_overrides=DECODE,generation_config=json.loads((args.model/'generation_config.json').read_text()),seed='unchanged sample_seed SHA2562026/key/dataset/split/index/filename/verbatim caption; independent of transport',coordinates='native box_2d ymin,xmin,ymax,xmax normalized0-1000 mapped once to original xyxy',parsing='native response parser then unchanged first box_2d; invalid first remains invalid, no union or GT selection',metrics='native integer GT continuous FP32 IoU>=.5/.7',runtime_versions={n:importlib.metadata.version(n) for n in ('torch','transformers','numpy','Pillow','safetensors')},datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,num_shards=args.num_shards,shard_id=args.shard_id,scope='project frozen-weight RGB-T adaptation, not author-native RGB-T')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('GEMMA4_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/gemma-4-E4B-it')
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-id',type=int,default=0)
    p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--seed',type=int,default=20261116)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.num_shards!=1 or args.shard_id!=0:p.error('This entry supports one GPU')
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):
        p.error('RGB-T must never write into RGB-only or T-only output roots')
    for path in (args.model,args.model/'integrity_verified.json',args.data_root,args.split_root):
        if not path.exists():raise FileNotFoundError(path)
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    target_device=torch.device(args.device)
    if target_device.type=='cuda' and not args.check_only:
        torch.cuda.set_device(target_device)
        if target_device.index is not None and torch.cuda.current_device()!=target_device.index:
            raise RuntimeError('Gemma4-E4B current CUDA device binding failed')
        print(f'Gemma4-E4B CUDA binding: requested={args.device} current=cuda:{torch.cuda.current_device()}',flush=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images; RGB+T raw sum; native BF16; shard {args.shard_id}/{args.num_shards}',flush=True)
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
        if any(r.get('seed')!=sample_seed('gemma4_e4b',ds,sp,r['index'],r['filename'],r['caption']) for r in rows):raise ValueError('Cached per-sample seed mismatch')
        print(f'{ds}/{sp}: resuming shard {args.shard_id} {len(rows)}/{len(selected)}',flush=True)
        if len(rows)<len(selected) and predictor is None:
            from gemma4_e4b_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,current_cuda_device=torch.cuda.current_device(),precision='native BF16',fusion='A+B',shard=args.shard_id,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),parameters=sum(x.numel() for x in predictor.model.parameters()),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),cuda=torch.version.cuda))
            atomic_json(args.output/'loading_info.json',predictor.loading)
            print('Gemma4-E4B RGB-T loaded: frozen native vision/projector A+B before original language scatter; native sampled512 and per-sample seed',flush=True)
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
                with torch.inference_mode():result=predictor(image,thermal,meta['caption'],sample_seed('gemma4_e4b',ds,sp,meta['index'],meta['filename'],meta['caption']))
                if str(args.device).startswith('cuda'):torch.cuda.synchronize(args.device)
                elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy']
                iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.0
                fusion_audit=predictor.last_fusion_audit
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B',shard_id=args.shard_id)
                append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(selected):
                    m=summary(rows,full_n,len(selected));print(f'{ds}/{sp} shard={args.shard_id} {len(rows)}/{len(selected)} global_index={meta["index"]} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(selected));count+=len(rows)
        atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=args.num_shards==1 and all(v['complete'] for x in metrics.values() for v in x.values()),records=count,shard_id=args.shard_id,num_shards=args.num_shards,protocol_sha256=sha256(spec_path)))
    print(f'Gemma4-E4B RGB-T shard complete: {args.shard_id}/{args.num_shards}; {count} rows',flush=True)

if __name__=='__main__':main()
