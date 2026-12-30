#!/usr/bin/env python3
"""CoVLM RGB-T: frozen native CLIP features added before original REC forward/reranking."""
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

MODEL_REPO = 'senfu/covlm-2.8b'
MODEL_REVISION = 'ece2d81ba3a7b436559cc571244e2bed081e1b01'
IDENTITY_FIELDS = ('index','filename','caption','gt_xyxy','input_modality')
SOURCE_REVISION = 'd8f41af5e2968ac7be457d2895d8314989734a73'
PREFIX = '<|endoftext|><|#image#|>' + '<PAD>'*256 + '<|#endofimage#|>'


def native_prompts(expression):
    text=expression.rstrip('.').strip().replace('"','').capitalize()
    prompt=f'{PREFIX}<|#object#|>{text}<|#endofobject#|><|#visual#|>'
    rerank_text=text.lower().strip()
    if rerank_text.split(' ')[0] not in ['a','an','the','one','two','three','four','five','six','seven','eight','nine','ten','several','some']:
        rerank_text='a '+rerank_text
    rerank=f'{PREFIX}There is<|#object#|><|#previsual#|><|#prebox#|><|#object#|> {rerank_text}'
    return prompt,rerank,text,rerank_text


def reconstruct_response(response,width,height):
    if not isinstance(response,dict):raise ValueError('Expected native structured CoVLM response')
    boxes=response.get('native_boxes_xyxy_224');scores=response.get('native_scores')
    if not isinstance(boxes,list) or not isinstance(scores,list) or len(boxes)!=len(scores):
        raise ValueError('Malformed native boxes/scores')
    if any(not isinstance(b,list) or len(b)!=4 for b in boxes):raise ValueError('Malformed native box')
    boxes_array=np.asarray(boxes,dtype=response.get('native_boxes_dtype','float32')).reshape(-1,4)
    scores_array=np.asarray(scores,dtype=response.get('native_scores_dtype','float32')).reshape(-1)
    candidates=[[float(b[0])*width/224,float(b[1])*height/224,float(b[2])*width/224,float(b[3])*height/224] for b in boxes_array]
    kept=np.flatnonzero(scores_array>=scores_array[0]*.5).tolist() if scores else []
    if response.get('retained_indices')!=kept:raise ValueError('Native score-gate mismatch')
    losses=response.get('candidate_language_losses')
    if not isinstance(losses,list) or len(losses)!=len(kept):raise ValueError('Native reranking loss count mismatch')
    chosen=None;error=None
    if scores:
        if losses and all(math.isfinite(v) for v in losses):chosen=kept[int(np.argmin(losses))]
        else:error='Nonfinite/empty official candidate language losses'
    else:error='No candidate from official detector/NMS'
    if response.get('selected_index')!=chosen:raise ValueError('Native minimum-language-loss selection mismatch')
    pred=candidates[chosen] if chosen is not None else None
    if pred is not None and (not all(math.isfinite(v) for v in pred) or pred[2]<=pred[0] or pred[3]<=pred[1]):
        pred=None;error='Nonfinite or degenerate selected native box'
    return dict(pred_xyxy=pred,parse_error=error,candidate_boxes=candidates,candidate_scores=scores_array.tolist())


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
    return [x,y,x+w,y+h]


def caption(rec):
    # Keep source identity verbatim; native REC applies its own documented transform.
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
        parsed=reconstruct_response(row.get('response'),row['width'],row['height'])
        if any(row.get(k)!=v for k,v in parsed.items()):
            raise ValueError(f'Cached native CoVLM parser mismatch: {path}:{row["index"]}')
        prompt,rerank,text,rerank_text=native_prompts(row['caption'])
        has_scores=bool(row['response']['native_scores'])
        if row.get('prompt')!=prompt or row.get('rerank_prompt')!=(rerank if has_scores else None) or row.get('processed_expression')!=(rerank_text if has_scores else text):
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
    """Fresh read-only pinned complete checkpoint/config/vendor verification."""
    checkpoint=Path(checkpoint)
    if checkpoint.resolve()!=(ROOT/'checkpoints/covlm-2.8b').resolve():raise ValueError('Expected canonical CoVLM checkpoint')
    manifest_path=checkpoint/'integrity_verified.json';manifest=json.loads(manifest_path.read_text())
    provenance_path=checkpoint/'download_provenance.json';provenance=json.loads(provenance_path.read_text())
    expected=dict(repo=MODEL_REPO,revision=MODEL_REVISION)
    if any(manifest.get(k)!=v or provenance.get(k)!=v for k,v in expected.items()):raise ValueError('Pinned CoVLM provenance mismatch')
    if set(manifest.get('sha256',{}))!={'checkpoint_15000.pt'}:raise ValueError('Expected complete official checkpoint hash')
    weights=sha256(checkpoint/'checkpoint_15000.pt')
    if weights!=manifest['sha256']['checkpoint_15000.pt']:raise ValueError('Complete official CoVLM checkpoint SHA256 mismatch')
    source_path=ROOT/'configs/references/covlm/source_git_blob_verification.json';source=json.loads(source_path.read_text())
    if source.get('revision')!=SOURCE_REVISION:raise ValueError('CoVLM vendor revision mismatch')
    vendor_sha={}
    for name,expected_blob in source['files'].items():
        path=ROOT/'vendor/CoVLM_zenith'/name;data=path.read_bytes()
        git_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+bytes([0])+data).hexdigest()
        if git_blob!=expected_blob:raise ValueError('Original vendor source mismatch: '+name)
        vendor_sha[name]=hashlib.sha256(data).hexdigest()
    config=ROOT/'checkpoints/covlm-pythia-2.8b-config';token_manifest=json.loads((config/'integrity_verified.json').read_text())
    if token_manifest.get('repo')!='EleutherAI/pythia-2.8b' or token_manifest.get('revision')!='2a259cdd96a4beb1cdf467512e3904197345f6a9':raise ValueError('Pythia config/tokenizer provenance mismatch')
    token_sha={name:sha256(config/name) for name in ('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json')}
    print('Read-only CoVLM verification passed: complete checkpoint,1528 official source blobs, Pythia config/tokenizer',flush=True)
    return dict(**expected,manifest_sha256=sha256(manifest_path),provenance_sha256=sha256(provenance_path),
        actual_checkpoint_sha256=weights,source_revision=SOURCE_REVISION,source_manifest_sha256=sha256(source_path),vendor_sha256=vendor_sha,
        tokenizer_sha256=token_sha,tokenizer_manifest_sha256=sha256(config/'integrity_verified.json'))


def protocol(args,annotations):
    import importlib.metadata
    import transformers
    integrity=checkpoint_integrity(args.model)
    names=['evaluate_covlm_rgbt_zenith.py','covlm_rgbt_runtime_zenith.py','covlm_rgbt_bootstrap_zenith.py','run_covlm_rgbt_parallel_zenith.py','covlm_runtime_zenith.py','rexseek_resume.py','verify_mllm_zero_shot.py']
    fingerprints={'scripts/'+name:sha256(ROOT/'scripts'/name) for name in names}
    fingerprints['scripts/custom_tasks/covlm_rgbt_zenith.sh']=sha256(ROOT/'scripts/custom_tasks/covlm_rgbt_zenith.sh')
    versions={name:importlib.metadata.version(name) for name in ('torch','torchvision','open-clip-torch','timm','tokenizers')}
    versions['transformers_source']=transformers.__version__
    return dict(version=1,method='CoVLM-2.8B RGB-T frozen feature sum',input_modality='RGB+T',
        fusion='same frozen CLIP224 and vis_proj separately encode RGB/T; raw corresponding post-vis_proj [1,1,256,2560] A+B consumed by native language/detector/ROI reranking',
        fusion_operator='A+B',weights='same FP32 frozen complete checkpoint; native FP16 autocast; no averaging/trainable addition/dimension change',
        repository=MODEL_REPO,revision=MODEL_REVISION,integrity=integrity,source_sha256=fingerprints,
        precision='native FP32 model plus official FP16 autocast; no quantization/offload',
        thermal='stored uint8 first channel repeated3; no pseudocolor/equalization/windowing',
        preprocessing='original matched geometry; official refcoco.py PIL square stretch224 then native OpenCLIP DataComp processor',
        text='official RefCOCO object/visual special-token template, then author candidate LM-loss template',
        expression='official rstrip(period)/strip/remove quotes/capitalize, rerank lower/article policy',
        prediction='official detector/NMS; retain scores>=first*.5; minimum native LM loss; never GT selection or union',
        coordinates='native detector xyxy224 scaled independently to original width/height; out-of-bounds retained',
        generation=dict(native_forward=True,nms_threshold=.45,detector_score_threshold=.01,language_reranking=True),
        metrics='original float GT xywh to xyxy; continuous float32 IoU>=.5/>=.7; invalid remain denominator',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,seed=args.seed,runtime_versions=versions,
        num_shards=args.num_shards,shard_id=args.shard_id,sharding='original index modulo num_shards within every split',
        geometry='dataset pair dimensions checked; spatial registration assumed not estimated',
        scope='project frozen zero-shot RGB-T feature-sum adaptation, not author-native RGB-T release')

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
        print(f'CoVLM RGB-T merged {total} expressions across {len(plans)} splits; exact index coverage verified',flush=True)
        print(json.dumps(all_metrics,ensure_ascii=False,indent=2),flush=True)
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('COVLM_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/covlm-2.8b')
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
            raise RuntimeError('CoVLM current CUDA device binding failed')
        print(f'CoVLM CUDA binding: requested={args.device} current=cuda:{torch.cuda.current_device()}',flush=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images; RGB+T raw sum; FP32 weights/FP16 autocast; shard {args.shard_id}/{args.num_shards}',flush=True)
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
            from covlm_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device,ROOT)
            atomic_json(args.output/'loading_info.json',predictor.loading)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,current_cuda_device=torch.cuda.current_device(),precision='FP32 weights+FP16 autocast',fusion='A+B',shard=args.shard_id,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),parameters=sum(x.numel() for x in predictor.model.parameters()),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),cuda=torch.version.cuda))
            print('CoVLM RGB-T loaded: frozen native FP32 CLIP224/vis_proj raw sum; FP16 autocast, official REC detector and LM-loss reranking',flush=True)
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
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B',shard_id=args.shard_id)
                append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(selected):
                    m=summary(rows,full_n,len(selected));print(f'{ds}/{sp} shard={args.shard_id} {len(rows)}/{len(selected)} global_index={meta["index"]} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(selected));count+=len(rows)
        atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=args.num_shards==1 and all(v['complete'] for x in metrics.values() for v in x.values()),records=count,shard_id=args.shard_id,num_shards=args.num_shards,protocol_sha256=sha256(spec_path)))
    print(f'CoVLM RGB-T shard complete: {args.shard_id}/{args.num_shards}; {count} rows',flush=True)


if __name__=='__main__':main()
