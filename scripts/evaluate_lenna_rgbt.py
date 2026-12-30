#!/usr/bin/env python3
"""Lenna-7B native single-GPU RGB+T raw projected-feature evaluation."""
import argparse
from collections import Counter
import fcntl,hashlib,importlib.metadata,json,math,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row,atomic_json,read_rows,validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from lenna_rgbt_runtime import build_prompt
PROMPT='official llava_v1: Please detect the {expression} in this image.'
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
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        if row.get('input_phrase')!=row['caption'] or row.get('prompt')!=build_prompt(row['caption']):raise ValueError('Cached original phrase/conversation differs')
        boxes=row['candidate_boxes'];scores=row['candidate_scores'];error=row.get('parse_error');selected=max(range(len(scores)),key=scores.__getitem__) if scores else None
        if len(boxes)!=len(scores):raise ValueError('Cached candidates/scores differ')
        if not error:
            if row.get('selected_index')!=selected or selected is None or boxes[selected]!=row['pred_xyxy']:raise ValueError('Cached native top score selection differs')
            box=row['pred_xyxy'];w,h=row['width'],row['height']
            if len(box)!=4 or not all(math.isfinite(x) for x in box) or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise ValueError('Cached native box geometry differs')
        elif row['pred_xyxy'] is not None:raise ValueError('Invalid native DET result must miss')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['clip_raw_sum_exact','actual_language_features_text_exact']):raise ValueError('Cached CLIP fusion missing')
        if any(audit.get(k,0)<1 or audit.get(k)!=audit.get('clip_fusion_calls') for k in ['clip_rgb_calls','clip_thermal_calls','clip_fusion_calls','language_prefill_calls']):raise ValueError('Cached native CLIP/LLM call counts differ')
        if audit.get('native_det_branch_used'):
            if not all(audit.get(k) for k in ['detector_raw_sum_exact','actual_detector_features_exact']) or any(audit.get(k)!=1 for k in ['detector_rgb_calls','detector_thermal_calls','detector_fusion_calls','detector_consumer_calls']):raise ValueError('Cached detector fusion missing')
        elif not error or any(audit.get(k) for k in ['detector_rgb_calls','detector_thermal_calls','detector_fusion_calls','detector_consumer_calls']):raise ValueError('Native DET rejection/calls differ')
        score=float(box_iou_float32(row['pred_xyxy'],row['gt_xyxy'])) if row['pred_xyxy'] is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached native FP32 IoU differs')


def protocol(args,annotations):
    import inspect,subprocess
    import transformers.models.llama.modeling_llama as llama
    import transformers.generation.utils as generation
    import mmdet.models.detectors.single_stage as detector
    cp=ROOT/'checkpoints/lenna-7b';identity=json.loads((cp/'integrity_verified.json').read_text());revision='94be18f4f00d07877e615bcd9a932ca8189f4f76'
    if identity['repo']!='mtgv/Lenna-7B' or identity['revision']!=revision:raise ValueError('Official Lenna identity differs')
    weights={}
    for name,digest in identity['sha256'].items():
        if sha256(cp/name)!=digest:raise ValueError('Official weight SHA mismatch: '+name)
        weights[name]=digest
    for name,digest in identity['metadata_git_blob_sha1'].items():
        data=(cp/name).read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=digest:raise ValueError('Official metadata mismatch: '+name)
        weights[name]=sha256(cp/name)
    auxiliary={}
    for slug in ['clip-vit-large-patch14','bert-base-uncased']:
        folder=ROOT/'checkpoints'/slug;manifest=folder/('integrity_verified.json' if slug.startswith('clip') else 'download_provenance.json');entry=json.loads(manifest.read_text())
        hashes=entry['sha256'] if 'sha256' in entry else {n:v['sha256'] for n,v in entry['files'].items()}
        for n,h in hashes.items():
            if sha256(folder/n)!=h:raise ValueError('Auxiliary checkpoint SHA differs: '+slug+'/'+n)
        auxiliary[slug]=dict(identity=entry,actual_sha256=hashes)
    vendor=ROOT/'vendor/Lenna_zenith';commit=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if commit!='e4542da468d02dc5944aa9d87e260d7c55b2e57c':raise ValueError('Pinned author code commit differs')
    authored={}
    for n in ['chat.py','model/Lenna.py','model/llava/model/llava_arch.py','model/grounding_dino/grounding_dino.py','utils/create_test_annfile_mmdet.py','model/llava/conversation.py']:
        original=subprocess.check_output(['git','-C',str(vendor),'show',commit+':'+n])
        if (vendor/n).read_bytes()!=original:raise ValueError('Author source differs: '+n)
        authored[n]=sha256(vendor/n)
    names=['scripts/evaluate_lenna_rgbt.py','scripts/lenna_rgbt_runtime.py','scripts/lenna_rgbt_bootstrap.py','scripts/custom_tasks/lenna_rgbt.sh','scripts/custom_tasks/common.sh','scripts/lenna_runtime_zenith.py','scripts/lenna_thermal_runtime_zenith.py','scripts/evaluate_lenna_zenith.py','scripts/evaluate_lenna_thermal_zenith.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='mtgv/Lenna-7B',revision=revision,official_files_sha256=weights,auxiliary_checkpoints=auxiliary,source_sha256={n:sha256(ROOT/n) for n in names},native_library_sources={m.__name__:sha256(inspect.getfile(m)) for m in [llama,generation,detector]},author_source_commit=commit,author_source_sha256=authored,
        input_modality='RGB+T',fusion='same frozen complete CLIP+projector and detector backbone+neck both twice raw A+B before respective first text interactions',fusion_operator='A+B',
        input_policy='original RGB and uint8 T first channel repeat3; BOTH native CLIP224 and MMDet800/1333 preprocessing, matching paired sizes required',
        task=PROMPT,expression_policy='unchanged original verbatim phrase in llava_v1 and detector caption',precision='FP32 no autocast',
        generation=dict(max_new_tokens=512,num_beams=1,do_sample=False,use_cache=False,output_hidden_states=True,return_dict_in_generate=True),
        decoding='unchanged native [DET] validation and detection prediction; highest native candidate score; no visual threshold/GT choice/union',
        metrics='unchanged integer xywh GT; FP32 continuous IoU>=.5/.7; invalids misses',datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),
        runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','mmcv','mmdet','mmengine']},single_process=True,scope='project frozen RGB-T adaptation, not author-native RGB-T')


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
    torch.manual_seed(2026)
    if not args.check_only:torch.cuda.set_device(torch.device(args.device))
    plans,annotations,paths,preflight=make_plans(args,check_headers=True)
    for ds,sp,_,expected,_ in plans:
        for meta in expected:
            build_prompt(meta['caption'])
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
            from lenna_rgbt_runtime import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                model_dtype=str(predictor.model.dtype),parameters=sum(p.numel() for p in predictor.model.parameters()),
                trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                processor=predictor.processor.to_dict(),attention='native eager',
                model_generation_config=predictor.model.generation_config.to_dict(),loading=predictor.loading,actual_gpu_count=1,distributed=False))
            print('Lenna-7B RGB-T loaded: frozen BOTH CLIP+projector AND detector backbone+neck raw A+B / original llava_v1 DET workflow / FP32 native512; single process',flush=True)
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
                row=dict(**(meta|result),iou=iou,width=w,height=h,thermal_mode=mode,
                    rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                verify_rows([row],[meta],path);append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(expected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('Lenna-7B RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
