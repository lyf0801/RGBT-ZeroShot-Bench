#!/usr/bin/env python3
"""Single-GPU GroundAnything RGB-T native DLM/REC feature addition."""
import argparse,contextlib,fcntl,hashlib,importlib.metadata,json,math,os,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
GA=ROOT/'vendor/GroundAnything'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(GA)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row,atomic_json,read_rows,validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from evaluate_groundanything_thermal_zenith import prepare_phrase,tokenizer_contract
from grounding_anything.protocol import build_refer_bbox_prompt,validate_prompt_answer_pair
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
IDENTITY_FIELDS=('index','filename','caption','gt_xyxy','input_modality','input_phrase')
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
            for row in expected:
                row['input_phrase']=prepare_phrase(row['caption'])
                build_refer_bbox_prompt(row['input_phrase'])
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

def decode(raw,finish,prompt,width,height):
    error=None;boxes=[]
    if not isinstance(raw,str) or finish!='stop':error='incomplete_or_nontext_response'
    else:
        try:
            entries=validate_prompt_answer_pair(prompt,raw,family='refer_bbox')
            boxes=[[int(v) for v in box] for entry in entries for box in entry.coordinates or ()]
        except ValueError as exc:error=str(exc)
    normalized=boxes[0] if boxes else None
    pixel=None if normalized is None else [v/999*max((width if i%2==0 else height)-1,0) for i,v in enumerate(normalized)]
    return dict(normalized_box=normalized,all_normalized_boxes=boxes,pred_xyxy=pixel,parse_error=error)

def verify_rows(rows,expected,path):
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        if row['prompt']!=build_refer_bbox_prompt(row['input_phrase']):raise ValueError('Cached native prompt mismatch')
        decoded=decode(row['raw_answer'],row['finish_reason'],row['prompt'],row['width'],row['height'])
        if any(row.get(k)!=v for k,v in decoded.items()):raise ValueError('Cached native decoding mismatch')
        if row.get('fusion')!='A+B' or len(row.get('pair_id',''))!=64:raise ValueError('Missing RGB-T provenance')
        score=box_iou_float32(row['pred_xyxy'],row['gt_xyxy']) if row['pred_xyxy'] is not None else 0.
        if not math.isfinite(row['iou']) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU mismatch')

def protocol(args,annotations):
    original=ROOT/'checkpoints/groundanything';bundle=GA/'weights/dlm_bundle_custom'
    integrity=json.loads((original/'integrity_verified.json').read_text())
    if integrity['repo']!='GroundingPI/GroundAnything' or integrity['revision']!='bce44c7dc699c6502e7b19ed5e5e62eb5a648970':raise ValueError('Official checkpoint mismatch')
    for n,h in integrity['sha256'].items():
        if sha256(original/n)!=h:raise ValueError('Original weight/tokenizer checksum mismatch: '+n)
    verified={};missing=[]
    for line in (bundle/'checksums.sha256').read_text().splitlines():
        h,n=line.split(maxsplit=1);n=n.lstrip('*')
        if not(bundle/n).is_file():
            if n=='.bundle-in-progress':missing.append(n);continue
            raise ValueError('Missing native bundle file: '+n)
        actual=sha256(bundle/n)
        if actual!=h:raise ValueError('Native bundle checksum mismatch: '+n)
        verified[n]=actual
    if 'model.safetensors' not in verified:raise ValueError('Bundle weights missing from native manifest')
    names=['scripts/evaluate_groundanything_rgbt_zenith.py','scripts/groundanything_rgbt_runtime_zenith.py','scripts/custom_tasks/groundanything_rgbt_zenith.sh','scripts/evaluate_groundanything_official.py','scripts/evaluate_groundanything_thermal_zenith.py','scripts/verify_mllm_zero_shot.py','scripts/rexseek_resume.py']
    names += [str(p.relative_to(ROOT)) for folder in [GA/'infer',GA/'grounding_anything'] for p in sorted(folder.rglob('*.py'))]
    names += [str(GA.relative_to(ROOT)/'vendor/sglang/sglang/srt'/n) for n in ['managers/mm_utils.py','managers/schedule_batch.py','models/qwen3.py']]
    from infer.decoding import decoder_settings
    return dict(version=1,model=integrity['repo'],revision=integrity['revision'],original_integrity=integrity,bundle_checksums=verified,missing_obsolete_bundle_sentinel=missing,source_sha256={n:sha256(ROOT/n) for n in names},input_modality='RGB+T',fusion='same frozen complete MoonViT3D+trained projector outputs raw A+B before native one-image prefill',single_process=True,precision='native BF16',decoder=decoder_settings('denoise'),request=dict(temperature=0,top_p=1.0,max_tokens=512,skip_special_tokens=False,spaces_between_special_tokens=False,ignore_eos=True,stop=['<|box_end|>'],no_stop_trim=True,custom_params=dict(gam_dlm_single_target=tokenizer_contract(original/'tokenizer.json'))),prompt='unchanged official build_refer_bbox_prompt(prepare_phrase(expression))',phrase_normalization='same current RGB/T Unicode Cc whitespace runs to ASCII space, then official NFC/trim/validation',coordinate_grid='0..999 to original (width-1,height-1)',selection='unchanged official validated single-target route, first returned bbox; no GT choice or union',preprocessing=json.loads((bundle/'preprocessor_config.json').read_text()),thermal='original uint8 stored first channel repeated3',metrics='integer GT and FP32 continuous IoU>=.5/.7',datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),versions={n:importlib.metadata.version(n) for n in ['torch','transformers','sglang','sgl-kernel','triton']},scope='project frozen-weight RGB-T adaptation; not author-native RGB-T')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('ZENITH_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS));p.add_argument('--limit',type=int);p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/n).resolve()) for n in ['custom_official_rgb','custom_official_t']):p.error('Singlemodal results protected')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images',flush=True);atomic_json(args.output/'paired_preflight.json',preflight)
    if args.check_only:return
    spec=protocol(args,annotations);spec_path=args.output/'protocol.json'
    if spec_path.exists():
        old=json.loads(spec_path.read_text())
        if old!=spec:raise ValueError('Protocol mismatch: '+', '.join(k for k in set(old)|set(spec) if old.get(k)!=spec.get(k)))
    else:
        if list(args.output.rglob('*_predictions.jsonl')):raise ValueError('Predictions without protocol')
        atomic_json(spec_path,spec)
    metrics={};count=0;runtime=None
    with contextlib.ExitStack() as stack:
        for ds,sp,records,expected,full_n in plans:
            path=args.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            rows=read_rows(path,repair_tail=True);verify_rows(rows,expected,path);print(f'{ds}/{sp}: resuming {len(rows)}/{len(expected)}',flush=True)
            if len(rows)<len(expected) and runtime is None:
                from groundanything_rgbt_runtime_zenith import Runtime
                runtime=stack.enter_context(Runtime(args.output/'service'));atomic_json(args.output/'runtime.json',dict(runtime.loading,python=sys.executable))
                print('GroundAnything RGB-T loaded: frozen native MoonViT+projector A+B; original BF16 SGLang DLM denoise; one GPU',flush=True)
            started=time.perf_counter()
            with path.open('a',encoding='utf8') as stream:
                for meta in expected[len(rows):]:
                    rgb,t=paths[meta['filename']];thermal,mode=read_thermal(t)
                    with Image.open(rgb) as im:w,h=im.size
                    t0=time.perf_counter();result=runtime.infer(rgb,thermal,meta['input_phrase']);elapsed=time.perf_counter()-t0
                    decoded=decode(result['raw_answer'],result['finish_reason'],result['prompt'],w,h)
                    if any(result.get(k)!=decoded[k] for k in ['normalized_box','all_normalized_boxes','parse_error']):raise ValueError('Native service/client parser mismatch')
                    result.update(decoded)
                    pred=result['pred_xyxy'];iou=box_iou_float32(pred,meta['gt_xyxy']) if pred is not None else 0.
                    with Image.open(rgb) as im:rgb_hash=hashlib.sha256(np.asarray(im.convert('RGB')).tobytes()).hexdigest()
                    row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,rgb_pixels_sha256=rgb_hash,thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                    verify_rows([row],[meta],path);append_row(stream,row);rows.append(row)
                    if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                        m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-started:.1f}s',flush=True)
            metrics.setdefault(ds,{})[sp]=summary(rows,full_n);count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)));print('GroundAnything RGB-T selected splits complete',flush=True)
if __name__=='__main__':main()
