#!/usr/bin/env python3
"""Native GroundingPI single-GPU raw RGB+T projected-feature evaluation."""
import argparse
from collections import Counter
import fcntl,hashlib,importlib.metadata,json,math,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
PI=ROOT/'vendor/GroundingPI'
sys.path[:0]=[str(PI),str(ROOT/'scripts'),str(ROOT)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row,atomic_json,read_rows,validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from groundingpi_protocol import prepare_phrase,build_refer_bbox_prompt,pixel_box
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


def verify_rows(rows,expected,path):
    from groundingpi_rgbt_runtime_zenith import decode_response
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        phrase=prepare_phrase(row['caption'])
        if row.get('input_phrase')!=phrase or row.get('query')!=build_refer_bbox_prompt(phrase):raise ValueError('Cached native phrase/task mismatch')
        response=dict(choices=[dict(message=dict(content=row['raw_answer']),finish_reason=row['finish_reason'])],usage=row['usage'])
        decoded=decode_response(response,row['width'],row['height'])
        if any(row.get(k)!=v for k,v in decoded.items()):raise ValueError('Cached native parser/first box/geometry differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','language_image_slots_exact','nonimage_slots_native','native_positions_equal']):
            raise ValueError('Cached exact fusion/consumer evidence missing')
        score=float(box_iou_float32(row['pred_xyxy'],row['gt_xyxy'])) if row['pred_xyxy'] is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached native FP32 IoU mismatch')


def protocol(args,annotations):
    cp=ROOT/'checkpoints/groundingpi';integrity=json.loads((cp/'integrity_verified.json').read_text())
    if (integrity['repo'],integrity['revision'])!=('GroundingPI/GroundingPI','08d397c8769f7f10b96ff6d56ee6f56acb04181f'):raise ValueError('Pinned model identity mismatch')
    shards=set(json.loads((cp/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shards.issubset(integrity['sha256']):raise ValueError('Incomplete checkpoint manifest')
    weights={}
    for name,expected in integrity['sha256'].items():
        actual=sha256(cp/name)
        if actual!=expected:raise ValueError('Official checkpoint checksum mismatch: '+name)
        weights[name]=actual
    from models.dependency_contract import verify_dependency
    fork_revision=verify_dependency('transformers',PI)
    names=['scripts/evaluate_groundingpi_rgbt_zenith.py','scripts/groundingpi_rgbt_runtime_zenith.py',
        'scripts/custom_tasks/groundingpi_rgbt_zenith.sh','scripts/custom_tasks/common.sh',
        'scripts/groundingpi_protocol.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py']
    names += [str(p.relative_to(ROOT)) for folder in ['infer','grounding_pi','models'] for p in sorted((PI/folder).rglob('*.py'))]
    entry=json.loads((PI/'third_party/manifest.json').read_text())['dependencies']['transformers']
    return dict(version=1,model=integrity['repo'],revision=integrity['revision'],weights_sha256=weights,
        checkpoint_assets={p.name:sha256(p) for p in cp.iterdir() if p.is_file() and p.suffix!='.safetensors'},
        source_sha256={n:sha256(ROOT/n) for n in names},bundled_transformers_revision=fork_revision,
        bundled_dependency_manifest_sha256=sha256(PI/'third_party/manifest.json'),bundled_source_manifest=entry['files'],
        input_modality='RGB+T',fusion='shared frozen complete MoonViT3D+projector features raw A+B before image embedding scatter',fusion_operator='A+B',
        input_policy='original RGB bytes; stored uint8 T first channel repeated3, original size; native K3/MoonViT processor for each; identical grids and positions required',
        task='official build_refer_bbox_prompt(prepare_phrase(original_caption))',phrase_policy='latest Cc whitespace compatibility plus official NFC/strip/validation',
        precision='native BF16',attention='native SDPA',thinking=False,image_max_token_num=512,
        backend='unchanged official infer.serve_vlm.Engine.complete called in-process; HTTP transport omitted',
        service=dict(max_new_tokens=8192,max_model_len=16384,max_images=1,temperature=0.,top_p=1.,top_k=0,repetition_penalty=1.),
        request=dict(max_tokens=4096,temperature=0,skip_special_tokens=False,spaces_between_special_tokens=False),
        decoding='official parse_response bbox canonical grammar/finish; first returned box; 0..999 -> (width-1,height-1); no union/GT selection',
        metrics='original int xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),
        runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','Pillow']},single_process=True,
        scope='project frozen-weight RGB-T adaptation, not author-native RGB-T')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('ZENITH_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.limit is not None and args.output.name=='full':p.error('Limited diagnostic cannot write full')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.splits))!=len(args.splits):p.error('Duplicate split/dataset')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):p.error('Singlemodal outputs protected')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    if not args.check_only:torch.cuda.set_device(torch.device(args.device))
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    for _,_,_,expected,_ in plans:
        for meta in expected:build_refer_bbox_prompt(prepare_phrase(meta['caption']))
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
        rows=read_rows(path,repair_tail=False);verify_rows(rows,expected,path)
        print(f'{ds}/{sp}: resuming {len(rows)}/{len(expected)}',flush=True)
        if len(rows)<len(expected) and predictor is None:
            from groundingpi_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                model_dtype=str(predictor.model.dtype),parameters=sum(p.numel() for p in predictor.model.parameters()),
                trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                processor=predictor.processor.image_processor.to_dict(),native_engine=predictor.engine.info,
                model_generation_config=predictor.model.generation_config.to_dict(),loading=predictor.loading,actual_gpu_count=1,distributed=False))
            print('GroundingPI RGB-T loaded: native frozen MoonViT3D+projector A+B, BF16/SDPA/nonthinking/512 image tokens; single process',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in expected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im:rgb=np.asarray(im.convert('RGB'));w,h=im.size
                thermal,mode=read_thermal(t_path)
                torch.cuda.synchronize(args.device);t0=time.perf_counter()
                result=predictor(rgb_path,thermal,meta['caption'])
                torch.cuda.synchronize(args.device);elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy'];iou=float(box_iou_float32(pred,meta['gt_xyxy'])) if pred is not None else 0.
                row=dict(meta,**result,iou=iou,width=w,height=h,thermal_mode=mode,
                    rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                verify_rows([row],[meta],path);append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(expected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('GroundingPI RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
