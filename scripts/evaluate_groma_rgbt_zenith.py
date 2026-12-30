#!/usr/bin/env python3
"""Single-GPU Groma RGB-T; native six-template REC and raw DINO A+B."""
import argparse,base64,fcntl,hashlib,importlib.metadata,json,math,os,random,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row,atomic_json,read_rows,validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from groma_rgbt_runtime_zenith import REVISION,groma_instructions
from cogvlm_groma_evaluation import template_plan
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
IDENTITY_FIELDS=('index','filename','caption','gt_xyxy','input_modality','template_index')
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

def make_plans(args, check_headers=False):
    plans=[];annotations={};unique={}
    for ds in args.datasets:
        for sp in args.splits:
            ann=split_path(args.split_root,ds,sp)
            records=torch.load(ann,map_location='cpu',weights_only=False)
            total=len(records)
            selected=records if args.limit is None else records[:args.limit]
            expected=[dict(index=i,filename=str(r[0]),caption=caption(r),gt_xyxy=gt_box(r),input_modality='RGB+T') for i,r in enumerate(selected)]
            templates=template_plan(args.seed,ds,sp,total)
            for row in expected:
                row['template_index']=templates[row['index']]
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

def rng_encode():return base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode('ascii')
def rng_decode(value):
    raw=base64.b64decode(value,validate=True)
    state=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy())
    if state.numel()!=torch.get_rng_state().numel():raise ValueError('CPU RNG state size mismatch')
    # Validate without changing the global generator.
    torch.Generator().set_state(state)
    return state

def normalize_result(result):
    pred=result['pred_xyxy']
    if pred is not None and (len(pred)!=4 or not all(math.isfinite(float(x)) for x in pred) or pred[2]<=pred[0] or pred[3]<=pred[1]):
        result.update(raw_invalid_pred_xyxy=pred,pred_xyxy=None,parse_error='nonfinite_or_degenerate_first_box')
    return result

def verify_rows(rows,expected,path):
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    tokens=json.loads((ROOT/'checkpoints/groma-7b-finetune/added_tokens.json').read_text())
    ids=[tokens[f'<r{i}>'] for i in range(100)]
    for row in rows:
        query=groma_instructions()[row['template_index']].format('<p>'+row['caption'].strip()+'</p>')
        if row.get('task_prompt')!=query:raise ValueError('Cached author task/template mismatch')
        boxes=row['all_predicted_boxes_cxcywh'];selected=[ids.index(t) for t in row['emitted_box_tokens'] if t in ids and ids.index(t)<len(boxes)]
        candidates=[]
        for i in selected:
            cx,cy,bw,bh=boxes[i];w,h=row['width'],row['height']
            corners=[(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h]
            candidates.append([max(0.,min(float(w if j%2==0 else h),v)) for j,v in enumerate(corners)])
        pred=normalize_result(dict(pred_xyxy=candidates[0] if candidates else None))['pred_xyxy']
        if row['selected_box_indices']!=selected or row['candidate_boxes']!=candidates or row['pred_xyxy']!=pred:raise ValueError('Cached native first-region decoding mismatch')
        if row.get('fusion')!='A+B':raise ValueError('Cached fusion mismatch')
        if not all(row.get('fusion_audit',{}).get(k) for k in ['all_hidden_states_raw_sum_exact','global_input_fused','ddetr_input_fused','roi_inputs_fused','language_visual_slots_exact','nonimage_slots_native']):raise ValueError('Missing fusion evidence')
        score=box_iou_float32(pred,row['gt_xyxy']) if pred is not None else 0.
        if not math.isfinite(row['iou']) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU mismatch')
        rng_decode(row['native_cpu_rng_after'])

def protocol(args,annotations):
    folder=ROOT/'checkpoints/groma-7b-finetune'
    integrity=json.loads((folder/'integrity_verified.json').read_text())
    if integrity['repo']!='FoundationVision/groma-7b-finetune' or integrity['revision']!=REVISION:raise ValueError('Official checkpoint mismatch')
    for name,digest in integrity['sha256'].items():
        if sha256(folder/name)!=digest:raise ValueError('Weight checksum mismatch: '+name)
    assets={p.name:sha256(p) for p in folder.iterdir() if p.is_file() and p.suffix!='.bin'}
    names=['scripts/evaluate_groma_rgbt_zenith.py','scripts/groma_rgbt_runtime_zenith.py','scripts/custom_tasks/groma_rgbt_zenith.sh','scripts/cogvlm_groma_runtime.py','scripts/cogvlm_groma_evaluation.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py']
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/'vendor/Groma/groma').rglob('*.py'))]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/'vendor/Groma/mmdet').rglob('*.py'))]
    for family in ['dinov2','llama']:
        base=ROOT/'.venvs/cogvlm/lib/python3.10/site-packages/transformers/models'/family
        names += [str(p.relative_to(ROOT)) for p in sorted(base.glob('*.py'))]
    return dict(version=1,model=integrity['repo'],revision=REVISION,weights_sha256=integrity['sha256'],assets_sha256=assets,source_sha256={n:sha256(ROOT/n) for n in names},input_modality='RGB+T',fusion='raw DINO all hidden states A+B before global/DDETR/ROI; same frozen weights',templates=groma_instructions(),template_policy='latest singlemodal six author templates; per-full-split SHA256 seeded random.Random plan',seed=args.seed,native_proposal_rng='torch.manual_seed once before model initialization; native CPU randperm; state recorded after every row and restored for resume',preprocessing='native OpenCV/MMDetection448 square Resize Normalize Pad; no external resize',precision='native FP32',generation=dict(use_cache=True,do_sample=False,max_new_tokens=3,return_dict_in_generate=True,output_hidden_states=True),decoding='first emitted valid region index; original normalized cxcywh to original pixels, clamp; degenerate first invalid; no GT selection or union',box_score_thres=.15,thermal='stored uint8 first channel repeated3',metrics='native integer GT and FP32 continuous IoU>=.5/.7',datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','transformers','torchvision','mmcv-full']},single_process=True,scope='project frozen-weight RGB-T adaptation; not author-native RGB-T')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('ZENITH_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=2026);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):p.error('Singlemodal results protected')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images',flush=True)
    atomic_json(args.output/'paired_preflight.json',preflight)
    if args.check_only:return
    torch.manual_seed(args.seed);torch.cuda.set_device(torch.device(args.device));torch.cuda.manual_seed(args.seed)
    spec=protocol(args,annotations);spec_path=args.output/'protocol.json'
    if spec_path.exists():
        previous=json.loads(spec_path.read_text())
        if previous!=spec:raise ValueError('Protocol mismatch: '+', '.join(k for k in set(previous)|set(spec) if previous.get(k)!=spec.get(k)))
    else:
        if list(args.output.rglob('*_predictions.jsonl')):raise ValueError('Predictions without protocol')
        atomic_json(spec_path,spec)
    predictor=None;metrics={};count=0;last_saved_rng=None
    for ds,sp,records,expected,full_n in plans:
        path=args.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        rows=read_rows(path,repair_tail=True);verify_rows(rows,expected,path)
        print(f'{ds}/{sp}: resuming {len(rows)}/{len(expected)}',flush=True)
        if rows:last_saved_rng=rows[-1]['native_cpu_rng_after']
        if len(rows)<len(expected):
            if predictor is None:
                from groma_rgbt_runtime_zenith import Runtime
                predictor=Runtime(args.device)
                atomic_json(args.output/'runtime.json',dict(predictor.loading,python=sys.executable,torch=torch.__version__,device=args.device,current_cuda_device=torch.cuda.current_device(),generation=predictor.model.generation_config.to_dict(),trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad),actual_gpu_count=1,distributed=False))
                print('Groma RGB-T loaded: frozen FP32 DINO all-layer A+B; native global/DDETR/ROI, six templates, greedy3; single process',flush=True)
            if last_saved_rng is not None:torch.set_rng_state(rng_decode(last_saved_rng))
        started=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in expected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im:image=im.convert('RGB')
                thermal,mode=read_thermal(t_path);w,h=image.size
                torch.cuda.synchronize(args.device);t0=time.perf_counter()
                result=normalize_result(predictor(image,thermal,meta['caption'],meta['template_index']))
                torch.cuda.synchronize(args.device);elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy'];iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.
                # template_index is already present in meta.
                result.pop('template_index')
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B',native_cpu_rng_after=rng_encode())
                verify_rows([row],[meta],path)
                append_row(stream,row);rows.append(row);last_saved_rng=row['native_cpu_rng_after']
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-started:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n);count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('Groma RGB-T selected splits complete',flush=True)
if __name__=='__main__':main()
