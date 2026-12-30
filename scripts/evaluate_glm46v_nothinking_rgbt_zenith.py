#!/usr/bin/env python3
"""GLM-4.6V-Flash non-thinking single-process RGB-T raw visual A+B."""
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
from glm46v_nothinking_rgbt_runtime_zenith import PROMPT,REVISION,decode_boxes,sample_seed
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
        pred,error=decode_boxes(row['response'],row['width'],row['height'])
        if row.get('pred_xyxy')!=pred or row.get('parse_error')!=error:raise ValueError('Cached native unique-final-box parser mismatch')
        if row.get('thinking_mode')!='disabled' or row.get('fusion')!='A+B':raise ValueError('Cached mode mismatch')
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

def protocol(args, annotations):
    integrity=json.loads((args.model/'integrity_verified.json').read_text())
    if integrity['repo']!='zai-org/GLM-4.6V-Flash' or integrity['revision']!=REVISION:
        raise ValueError('Official checkpoint/revision mismatch')
    weights={n:sha256(args.model/n) for n in integrity['sha256']}
    if weights!=integrity['sha256']:raise ValueError('Original official weight SHA256 mismatch')
    assets={p.name:sha256(p) for p in args.model.iterdir() if p.is_file() and not p.name.endswith('.safetensors')}
    shards=set(json.loads((args.model/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shards.issubset(weights):raise ValueError('Missing verified weight shard')
    names=['scripts/evaluate_glm46v_nothinking_rgbt_zenith.py','scripts/glm46v_nothinking_rgbt_runtime_zenith.py','scripts/glm46v_nothinking_rgbt_bootstrap_zenith.py','scripts/custom_tasks/glm46v_nothinking_rgbt_zenith.sh','scripts/evaluate_glm46v_nothinking.py','scripts/evaluate_glm46v_nothinking_thermal.py','scripts/glm46v_nothinking_thermal_bootstrap.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','.venvs/glm46v_zenith/runtime/transformers/models/glm4v/modeling_glm4v.py','.venvs/glm46v_zenith/runtime/transformers/models/glm4v/processing_glm4v.py','.venvs/glm46v_zenith/runtime/transformers/models/glm4v/image_processing_glm4v.py']
    names += ['.venvs/glm46v_zenith/runtime/transformers/models/glm46v/processing_glm46v.py',
              '.venvs/glm46v_zenith/runtime/transformers/models/glm46v/image_processing_glm46v.py']
    single={}
    for mode in ['rgb','t']:
        p=ROOT/f'runs/custom_official_{mode}/glm46v_nothinking/full/protocol.json'
        old=json.loads(p.read_text())
        if old['prompt']!=PROMPT or old['thinking_mode']!='disabled' or old['generation']['max_new_tokens']!=8192 or old['attention']!='official Transformers default SDPA':raise ValueError('Current native nonthinking task/config differs from history')
        script='evaluate_glm46v_nothinking.py' if mode=='rgb' else 'evaluate_glm46v_nothinking_thermal.py'
        if sha256(ROOT/'scripts'/script)!=old['evaluator_sha256']:raise ValueError('Original singlemodal evaluator changed')
        single[str(p.relative_to(ROOT))]=sha256(p)
    return dict(version=1,model=integrity['repo'],revision=REVISION,input_modality='RGB+T',fusion='raw F_RGB+F_T after complete native vision/downsample/merger and native split, before language image-slot scatter',fusion_operator='A+B',weights_sha256=weights,asset_sha256=assets,source_sha256={n:sha256(ROOT/n) for n in names},singlemodal_protocol_sha256=single,prompt=PROMPT,thinking_mode='disabled',chat=dict(enable_thinking=False,add_generation_prompt=True,tokenize=True),precision='BF16',attention='native default SDPA',generation=dict(max_new_tokens=8192,other_parameters='native checkpoint generation_config.json'),generation_config=json.loads((args.model/'generation_config.json').read_text()),seed='native sha256(dataset/split/index) first32bits',thermal='stored uint8 first-channel repeated3',preprocessing='original image + unchanged native AutoProcessor; paired grids/text/patch positions must match',decoding='native final-answer unique normalized0-1000 xyxy; multiple/missing/invalid boxes miss; no GT selection',metrics='native integer GT; FP32 continuous IoU>=.5/.7',datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','transformers','tokenizers','accelerate']},single_process=True,scope='project frozen-weight RGB-T adaptation, not author-native RGB-T')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('GLM46V_DATA_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/glm-4.6v-flash-9b')
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):p.error('Singlemodal results protected')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    if not args.check_only:torch.cuda.set_device(torch.device(args.device))
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images',flush=True)
    atomic_json(args.output/'paired_preflight.json',preflight)
    if args.check_only:return
    spec=protocol(args,annotations);spec_path=args.output/'protocol.json'
    if spec_path.exists():
        previous=json.loads(spec_path.read_text())
        if previous!=spec:raise ValueError('Protocol mismatch: '+', '.join(k for k in set(previous)|set(spec) if previous.get(k)!=spec.get(k)))
    else:
        if list(args.output.rglob('*_predictions.jsonl')):raise ValueError('Predictions without protocol')
        atomic_json(spec_path,spec)
    predictor=None;metrics={};count=0
    for ds,sp,records,expected,full_n in plans:
        path=args.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        rows=read_rows(path,repair_tail=True);verify_rows(rows,expected,path)
        if any(r.get('seed')!=sample_seed(ds,sp,r['index']) for r in rows):raise ValueError('Cached native seed mismatch')
        print(f'{ds}/{sp}: resuming {len(rows)}/{len(expected)}',flush=True)
        if len(rows)<len(expected) and predictor is None:
            from glm46v_nothinking_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device)
            atomic_json(args.output/'loading_info.json',predictor.loading)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,current_cuda_device=torch.cuda.current_device(),precision=str(predictor.model.dtype),attention=predictor.model.config._attn_implementation,vision_attention=predictor.model.model.visual.config._attn_implementation,thinking='disabled',generation=predictor.model.generation_config.to_dict(),parameters=sum(x.numel() for x in predictor.model.parameters()),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),actual_gpu_count=1,distributed=False))
            print('GLM-4.6V-Flash RGB-T loaded: frozen shared native vision/merger A+B; BF16/SDPA, thinking disabled; single process',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in expected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im:image=im.convert('RGB')
                thermal,mode=read_thermal(t_path);w,h=image.size
                if (w,h)!=(thermal.shape[1],thermal.shape[0]):raise ValueError('Paired geometry mismatch')
                torch.cuda.synchronize(args.device);t0=time.perf_counter()
                result=predictor(image,thermal,meta['caption'],sample_seed(ds,sp,meta['index']))
                torch.cuda.synchronize(args.device);elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy'];iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                verify_rows([row],[meta],path)
                append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n);count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('GLM-4.6V-Flash RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
