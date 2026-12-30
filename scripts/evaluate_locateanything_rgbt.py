#!/usr/bin/env python3
"""LocateAnything-3B native single-GPU RGB+T raw visual-feature evaluation."""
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
from evaluate_locateanything import PROMPT,GENERATION,REVISION,AUTHOR_README_SHA256,author_functions,select_box,seed_for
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
    x,y,w,h = map(float,rec[2])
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
    functions=author_functions(ROOT/'checkpoints/locateanything-3b')
    for row in rows:
        if row.get('task_prompt')!=PROMPT.format(expression=row['caption']):raise ValueError('Native single-instance task differs')
        pred,boxes,error=select_box(row['raw_answer'],row['width'],row['height'],functions)
        if (row.get('pred_xyxy'),row.get('candidate_boxes'),row.get('parse_error'))!=(pred,boxes,error):raise ValueError('Native first parsed box differs')
        if row.get('sample_seed')!=seed_for(row['dataset'],row['split'],row['index'],row['filename'],row['caption'],2026):raise ValueError('Current identity seed differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','native_text_and_geometry_exact','actual_language_image_and_text_slots_exact']):raise ValueError('Cached native fusion missing')
        if any(audit.get(k)!=1 for k in ['vision_rgb_calls','vision_thermal_calls','projection_rgb_calls','projection_thermal_calls','image_scatter_calls','first_decoder_layer_checks']):raise ValueError('Native call counts differ')
        if len(audit.get('projected_shape',[]))!=2 or audit['projected_shape'][-1]!=2048:raise ValueError('Native projected tokens differ')
        score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    from evaluate_locateanything import canonical_hash
    folder=ROOT/'checkpoints/locateanything-3b';integrity=json.loads((folder/'integrity_verified.json').read_text())
    if integrity['repo']!='nvidia/LocateAnything-3B' or integrity['revision']!=REVISION:raise ValueError('Pinned official revision differs')
    assets={};metadata={}
    for path in folder.iterdir():
        if not path.is_file():continue
        if path.suffix not in ['.json','.py','.safetensors','.txt','.md']:continue
        digest=sha256(path);assets[str(path.relative_to(ROOT))]=digest
        if path.name in integrity['sha256']:
            if digest!=integrity['sha256'][path.name]:raise ValueError('Official weight full SHA differs')
        elif path.name not in ['integrity_verified.json','download_provenance.json']:
            meta=folder/'.cache/huggingface/download'/(path.name+'.metadata')
            if not meta.is_file():raise ValueError('Official asset metadata missing: '+path.name)
            rev,oid,*_=meta.read_text().splitlines();data=path.read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
            if rev!=REVISION or oid!=blob:raise ValueError('Official asset pinned Git blob differs: '+path.name)
            metadata[path.name]=dict(revision=rev,git_blob=blob)
    if sha256(folder/'README.md')!=AUTHOR_README_SHA256:raise ValueError('Pinned native worker differs')
    for mode in ['rgb','t']:
        saved=json.loads((ROOT/'runs'/f'custom_official_{mode}/locateanything/full/protocol.json').read_text())
        if saved['prompt']!=PROMPT or saved['generation']!=GENERATION or saved['expression_normalization']!='none; preserve original case and whitespace':raise ValueError('Current singlemodal baseline drift')
    import transformers
    package=Path(transformers.__file__).parent
    installed={str(p.relative_to(ROOT)):sha256(p) for p in [package/'modeling_utils.py',package/'dynamic_module_utils.py']}
    names=['scripts/evaluate_locateanything_rgbt.py','scripts/locateanything_rgbt_runtime.py','scripts/locateanything_rgbt_bootstrap.py','scripts/custom_tasks/locateanything_rgbt.sh','scripts/evaluate_locateanything.py','scripts/custom_tasks/common.sh','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='nvidia/LocateAnything-3B',revision=REVISION,official_asset_sha256=assets,asset_metadata=metadata,installed_model_source_sha256=installed,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='complete native MoonViT and nonlinear mlp1 encode each modality separately; raw projected token A+B before native language image_processing; text/geometric quantities once',
        input_policy='original RGB / stored uint8 T first channel repeat3; original dynamic native processor, no external resize/pad',task=PROMPT,expression_policy='current verbatim expression; no lower/strip/whitespace rewrite',
        precision='native BF16 CUDA; no added autocast',generation=GENERATION,n_future_tokens=6,seed=2026,seed_identity='SAME current seed_for(seed,dataset,split,index,filename,raw caption), modality omitted',
        selection='author parse_boxes first raw-order box; invalid first is miss, no fallback/union/GT choice',paper_limit_note='retains CURRENT author worker2048 default for singlemodal comparability; paper recommends8192; not paper8192 claimed',
        metrics='floating xywh GT; FP32 continuous IoU>=.5/.7; invalid misses',datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),
        runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','numpy']},single_process=True,scope='project frozen RGB-T adaptation, not author-native RGB-T')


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
            from locateanything_rgbt_runtime import Runtime
            predictor=Runtime(device=args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                component_dtypes={name:str(next(component.parameters()).dtype) for name,component in [('vision',predictor.model.vision_model),('projection',predictor.model.mlp1),('language',predictor.model.language_model)]},
                loading=predictor.loading,actual_gpu_count=1,distributed=False))
            print('LocateAnything RGB-T loaded: frozen complete MoonViT and nonlinear projector raw A+B; current native ground_single/hybrid sampling2048; single process',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in expected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im:rgb=np.asarray(im.convert('RGB'));w,h=im.size
                thermal,mode=read_thermal(t_path)
                torch.cuda.synchronize(args.device);t0=time.perf_counter()
                seed=seed_for(ds,sp,meta['index'],meta['filename'],meta['caption'],2026)
                result=predictor(rgb_path,thermal,meta['caption'],seed)
                torch.cuda.synchronize(args.device);elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy'];iou=float(box_iou_float32(pred,meta['gt_xyxy'])) if pred is not None else 0.
                if (result['width'],result['height'])!=(w,h):raise ValueError('Native output dimensions differ')
                row=(meta|result)|dict(iou=iou,thermal_mode=mode,
                    rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                row.update(dataset=ds,split=sp)
                verify_rows([row],[meta],path);append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(expected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('LocateAnything-3B RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
