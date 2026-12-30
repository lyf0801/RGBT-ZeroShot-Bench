#!/usr/bin/env python3
"""LION-FlanT5-XXL native single-GPU RGB+T raw visual-feature evaluation."""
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
from lion_rgbt_runtime import build_task
from lion_runtime import parse_normalized_box
PROMPT='In the image <image>, can you locate {expression} and let me know its coordinates?'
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
    from lion_rgbt_runtime import TASK
    for row in rows:
        if row.get('input_phrase')!=row['caption'] or row.get('task')!=build_task(row['caption']):raise ValueError('Cached original phrase/task differs')
        tags=row.get('tags')
        if not isinstance(tags,list) or len(tags)!=1 or not isinstance(tags[0],str):raise ValueError('Native single RAM tag string required')
        prompt='According to <extra_id_0>, you are allowed to use or partially use the following tags: [{}]. '.format(tags[0])+row['task']
        if row.get('prompt')!=prompt:raise ValueError('Cached tag/question text differs')
        pred=parse_normalized_box(row['response'],row['width'],row['height'])
        if pred!=row['pred_xyxy']:raise ValueError('Cached native normalized first-box decoding differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['qformer_raw_sum_exact','aggregator_raw_sum_exact','ram_raw_sum_exact','actual_qformer_features_exact','actual_ram_features_exact','actual_t5_image_text_mask_exact']):raise ValueError('Cached fusion contract missing')
        if any(audit.get(k)!=1 for k in ['eva_rgb_calls','eva_thermal_calls','aggregator_rgb_calls','aggregator_thermal_calls','qformer_consumer_calls','ram_rgb_calls','ram_thermal_calls','ram_consumer_calls','t5_encoder_calls']):raise ValueError('Cached fusion/native consumer call counts differ')
        if audit.get('aggregator_levels')!=[38,28,18]:raise ValueError('Native EVA aggregator levels differ')
        score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached native FP32 IoU differs')


def protocol(args,annotations):
    import subprocess
    from lion_runtime import SOURCE_COMMIT,WEIGHT_REVISION,T5_REVISION
    assets={};manifests={}
    for folder,revision in [('lion-flant5-xxl',WEIGHT_REVISION),('flan-t5-xxl',T5_REVISION)]:
        entry=json.loads((ROOT/'checkpoints'/folder/'integrity_verified.json').read_text())
        if entry['revision']!=revision:raise ValueError('Pinned checkpoint revision differs: '+folder)
        for name,digest in entry['sha256'].items():
            path=ROOT/'checkpoints'/folder/name
            if sha256(path)!=digest:raise ValueError('Official weight SHA differs: '+str(path))
            assets[str(path.relative_to(ROOT))]=digest
        manifests[folder]=entry
        for path in (ROOT/'checkpoints'/folder).glob('*'):
            if path.is_file() and path.suffix in ('.json','.model'):assets[str(path.relative_to(ROOT))]=sha256(path)
    entry=json.loads((ROOT/'checkpoints/lion-flant5-xxl/ram_provenance.json').read_text());path=ROOT/'checkpoints/ram_swin_large_14m.pth'
    if sha256(path)!=entry['sha256']:raise ValueError('RAM official SHA differs')
    assets[str(path.relative_to(ROOT))]=entry['sha256'];manifests['ram']=entry
    path=ROOT/'checkpoints/groundinggpt-aux/eva_vit_g.pth';entry=json.loads(path.with_suffix('.pth.integrity.json').read_text())
    if sha256(path)!=entry['sha256']:raise ValueError('EVA official SHA differs')
    assets[str(path.relative_to(ROOT))]=entry['sha256'];manifests['eva']=entry
    entry=json.loads((ROOT/'checkpoints/bert-base-uncased/download_provenance.json').read_text());manifests['bert']=entry
    for name,info in entry['files'].items():
        path=ROOT/'checkpoints/bert-base-uncased'/name
        if sha256(path)!=info['sha256']:raise ValueError('BERT official SHA differs: '+name)
        assets[str(path.relative_to(ROOT))]=info['sha256']
    vendor=ROOT/'vendor/JiuTian-LION';commit=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if commit!=SOURCE_COMMIT:raise ValueError('Pinned author commit differs')
    authored={}
    for name in ['models/lion_t5.py','models/lion_adapters.py','models/eva_vit.py','models/Qformer.py','models/modeling_t5.py','models/base_model.py','ram/models/ram.py','ram/models/swin_transformer.py','preprocessors/lion_preprocessors.py']:
        data=subprocess.check_output(['git','-C',str(vendor),'show',commit+':'+name])
        if (vendor/name).read_bytes()!=data:raise ValueError('Author source differs: '+name)
        authored[name]=sha256(vendor/name)
    names=['scripts/evaluate_lion_rgbt.py','scripts/lion_rgbt_runtime.py','scripts/lion_rgbt_bootstrap.py','scripts/custom_tasks/lion_rgbt.sh','scripts/custom_tasks/common.sh','scripts/lion_runtime.py','scripts/lion_thermal_runtime_zenith.py','scripts/evaluate_lion.py','scripts/evaluate_lion_thermal_zenith.py','configs/lion_flant5xxl.yaml','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='daybreaksly/LION-FlanT5-XXL',revision=WEIGHT_REVISION,official_asset_sha256=assets,checkpoint_manifests=manifests,author_commit=commit,author_source_sha256=authored,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='same frozen EVA normalized last tokens before text-conditioned QFormer; complete pure-image multilevel aggregator+projection; RAM backbone+image_proj before label-query cross attention; each raw A+B',
        tag_policy='native RAM generate_tag once from fused image tokens; native class_threshold/delete_tag_index and original soft hint; no separate tags union',
        input_policy='original RGB / original uint8 T first channel repeat3; native EVA224 CLIP normalization and RAM384 transform; paired sizes must match',
        task=PROMPT,expression_policy='unchanged verbatim phrase; native tag prefix once',precision='native mixed: EVA FP16, T5 BF16, adapters/RAM FP32, native BF16 autocast; no blanket dtype conversion',
        generation=dict(use_nucleus_sampling=False,num_beams=5,max_new_tokens=256,min_length=1,top_p=.9,temperature=1,repetition_penalty=1.5,length_penalty=1.,num_captions=1,category='region_level'),
        decoding='unchanged first normalized xyxy in response; no GT choice/union',metrics='original integer xywh GT; FP32 continuous IoU>=.5/.7; invalids misses',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','timm','omegaconf','numpy']},
        single_process=True,scope='project frozen RGB-T adaptation, not author-native RGB-T')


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
            build_task(meta['caption'])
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
            from lion_rgbt_runtime import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                component_dtypes={name:str(next(component.parameters()).dtype) for name,component in [('eva',predictor.model.visual_encoder),('qformer',predictor.model.Qformer),('t5',predictor.model.t5_model),('ram',predictor.model.ram_model),('adapter_proj',predictor.model.adapter_proj)]},
                loading=predictor.model.checkpoint_load_audit,actual_gpu_count=1,distributed=False))
            print('LION-FlanT5-XXL RGB-T loaded: frozen EVA/QFormer, complete multilevel aggregator AND RAM tagging visual sums / original REC / native mixed precision beam5 max256; single process',flush=True)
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
                if (result['width'],result['height'])!=(w,h):raise ValueError('Native output dimensions differ')
                row=dict(**(meta|result),iou=iou,thermal_mode=mode,
                    rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                verify_rows([row],[meta],path);append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(expected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('LION-FlanT5-XXL RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
