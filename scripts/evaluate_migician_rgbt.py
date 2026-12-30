#!/usr/bin/env python3
"""Migician-7B native single-GPU RGB+T raw visual-feature evaluation."""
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
from migician_protocol import build_prompt,parse_response
MODEL_REVISION="4da400074f9fa4a08766b773a02583b58934c38c"
CODE_REVISION="7b868a20f762a97f4d1f28d1d4b3b28675b2490d"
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
        if row.get('input_phrase')!=row['caption'] or row.get('task_prompt')!=build_prompt(row['caption']):raise ValueError('Native expression/task differs')
        decoded=parse_response(row['response'],row['width'],row['height'])
        if any(row.get(k)!=v for k,v in decoded.items()) or row.get('completion')!=row['response']:raise ValueError('Native extraction/scaling/selection differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','actual_language_inputs_exact']):raise ValueError('Native fused visual paths/consumers missing')
        if any(audit.get(k)!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls']):raise ValueError('Native call counts differ')
        if len(audit.get('feature_shape',[]))!=2 or audit['feature_shape'][1]!=3584 or audit['feature_shape'][0]<1:raise ValueError('Native complete visual layout differs')
        pred=row['pred_xyxy'];score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    import subprocess
    folder=ROOT/'checkpoints/migician';manifest=json.loads((folder/'integrity_verified.json').read_text())
    if manifest['repo']!='Michael4933/Migician' or manifest['revision']!=MODEL_REVISION:raise ValueError('Official fixed checkpoint differs')
    expected=set(json.loads((folder/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(manifest['sha256']):raise ValueError('Incomplete shard manifest')
    metadata=json.loads((ROOT/'configs/references/migician/official_metadata.json').read_text());assets={}
    for path in folder.iterdir():
        if not path.is_file():continue
        key=str(path.relative_to(ROOT));digest=sha256(path);assets[key]=digest
        if path.name in manifest['sha256']:
            if digest!=manifest['sha256'][path.name]:raise ValueError('Official asset SHA differs '+key)
        elif path.name not in ['integrity_verified.json','download_provenance.json']:
            evidence=metadata[key]
            if evidence['repo']!=manifest['repo'] or evidence['revision']!=MODEL_REVISION or evidence['sha256']!=digest:raise ValueError('Official fixed metadata differs '+key)
    vendor=ROOT/'vendor/Migician';commit=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if commit!=CODE_REVISION:raise ValueError('Author Git revision differs')
    author={}
    for name in ['README.md','eval/MIG_bench_eval.py','eval/utils.py']:
        path=vendor/name;original=subprocess.check_output(['git','-C',str(vendor),'show',commit+':'+name])
        if path.read_bytes()!=original:raise ValueError('Author source bytes differ '+name)
        author[name]=sha256(path)
    import transformers,qwen_vl_utils
    package=Path(transformers.__file__).parent
    installed={str(path.relative_to(ROOT)):sha256(path) for path in (package/'models/qwen2_vl').glob('*.py')}
    installed.update({str(path.relative_to(ROOT)):sha256(path) for path in Path(qwen_vl_utils.__file__).parent.glob('*.py')})
    names=['scripts/evaluate_migician_rgbt.py','scripts/migician_rgbt_runtime.py','scripts/migician_rgbt_bootstrap.py','scripts/minicpm_migician_rgbt_dependencies.py','scripts/custom_tasks/migician_rgbt.sh','scripts/custom_tasks/common.sh','scripts/evaluate_migician.py','scripts/evaluate_migician_thermal_zenith.py','scripts/migician_protocol.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='Michael4933/Migician',revision=MODEL_REVISION,checkpoints=manifest,official_asset_sha256=assets,asset_metadata=metadata,author_commit=commit,author_source_sha256=author,installed_model_source_sha256=installed,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='complete native Qwen2VL visual+merger rawA+B before first language scatter; native full multimodal language decode thereafter',
        input_policy='original RGB / stored uint8 T firstchannel repeat3; native process_vision_info and checkpoint dynamic processor defaults',expression_policy='original verbatim, author README objectref question plus MIG-Bench qwen2_process format',prompt=build_prompt('{expression}'),
        generation=dict(max_new_tokens=128,other_parameters='unchanged checkpoint do_sampleTrue topk1 temperature.01 topp.001 cacheTrue',seed=1234),precision='native BF16 and FlashAttention2 vision/language, no quantization',
        selection='original MIGBench extract_bbox/y1*1.05 y2*1.10 cap.999 round.001/firstbox; original invalid policy; no GT choice/box union',metrics='original integer-truncated xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','transformers','Pillow','numpy','qwen-vl-utils','flash-attn']},single_process=True,scope='project frozen RGB-T adaptation, not author-native RGB-T')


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
    torch.manual_seed(1234)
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
        rows=read_rows(path,repair_tail=False);verify_rows(rows,expected,path)
        print(f'{ds}/{sp}: resuming {len(rows)}/{len(expected)}',flush=True)
        if len(rows)<len(expected) and predictor is None:
            from migician_rgbt_runtime import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                component_dtypes={name:str(next(component.parameters()).dtype) for name,component in [('vision',predictor.model.visual),('language',predictor.model.model)]},
                loading=predictor.loading,generation_config=predictor.model.generation_config.to_dict(),attention=predictor.model.config._attn_implementation,actual_gpu_count=1,distributed=False))
            print('Migician RGB-T loaded: frozen complete visual+merger rawA+B before native MIGBench language decode; BF16 FA2 native sampled128 topk1; single process',flush=True)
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
    print('Migician-7B RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
