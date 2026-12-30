#!/usr/bin/env python3
"""LLMDet-L native single-GPU RGB+T raw visual-feature evaluation."""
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
from llmdet_rgbt_runtime import build_task
PROMPT='native original expression; append . + space only when final char is not period; NLTK subject REC'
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
    for row in rows:
        if row.get('input_phrase')!=row['caption'] or row.get('rec_caption')!=build_task(row['caption']):raise ValueError('Cached native expression/caption differs')
        if row.get('original_size')!=[row.get('width'),row.get('height')]:raise ValueError('Cached native dimensions differ')
        mapping=row.get('subject_token_map',{})
        if not mapping or any(not ids or any(not isinstance(v,int) or v<0 or v>=256 for v in ids) for ids in mapping.values()):raise ValueError('Invalid subject token mapping')
        boxes=row.get('candidate_boxes',[]);scores=row.get('candidate_scores',[]);subjects=row.get('subject_scores',[]);ids=row.get('candidate_query_ids',[])
        if any(len(x)!=30 for x in [boxes,scores,subjects,ids]):raise ValueError('Native REC top30 required')
        if row.get('pred_xyxy')!=boxes[0] or row.get('score')!=scores[0] or not all(scores[i]>=scores[i+1] for i in range(29)):raise ValueError('Native spatial top1 ranking differs')
        if not all(isinstance(i,int) and 0<=i<900 for i in ids):raise ValueError('Native query index differs')
        width,height=row['original_size']
        if any(not all(math.isfinite(v) for v in box) or not(0<=box[0]<=width and 0<=box[2]<=width and 0<=box[1]<=height and 0<=box[3]<=height) for box in boxes):raise ValueError('Native clamp/finite boxes differ')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','native_positions_and_masks_exact','native_text_projection_exact','actual_joint_layer_fused_vision_and_text_exact','decoder_uses_jointly_updated_vision_and_text']):raise ValueError('Cached fusion/native consumers missing')
        if any(audit.get(k)!=1 for k in ['backbone_rgb_calls','backbone_thermal_calls','text_backbone_calls','text_projection_calls','joint_encoder_calls','actual_first_encoder_layer_calls','decoder_calls']):raise ValueError('Native single text/paired image call counts differ')
        if len(audit.get('feature_shapes',[]))!=5 or any(shape[0]!=1 or shape[1]!=256 for shape in audit['feature_shapes']):raise ValueError('All five native levels required')
        score=float(box_iou_float32(row['pred_xyxy'],row['gt_xyxy']))
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached native FP32 IoU differs')


def protocol(args,annotations):
    import subprocess
    from llmdet_rgbt_runtime import WEIGHT_SHA,WEIGHT_REVISION,OFFICIAL_COMMIT,SOURCE_SHA
    folder=ROOT/'checkpoints/llmdet_large';assets={};metadata={}
    for path in folder.iterdir():
        if not path.is_file():continue
        digest=sha256(path);assets[str(path.relative_to(ROOT))]=digest
        if path.name=='model.safetensors':
            if digest!=WEIGHT_SHA:raise ValueError('Pinned official weight SHA differs')
            continue
        info=(folder/'.cache/huggingface/download'/(path.name+'.metadata')).read_text().splitlines()
        data=path.read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if info[0]!=WEIGHT_REVISION or info[1]!=blob:raise ValueError('Pinned official asset revision/blob differs: '+path.name)
        metadata[path.name]=dict(revision=info[0],git_blob=blob)
    vendor=ROOT/'vendor/LLMDet';commit=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if commit!=OFFICIAL_COMMIT:raise ValueError('Pinned author source commit differs')
    authored={}
    for name in ['mmdet/models/detectors/grounding_dino.py','mmdet/models/dense_heads/grounding_dino_head.py','configs/val/grounding_dino_swin-t_refexp.py','mmdet/datasets/mdetr_style_refcoco.py','mmdet/evaluation/metrics/refexp_metric.py']:
        original=subprocess.check_output(['git','-C',str(vendor),'show',commit+':'+name])
        if (vendor/name).read_bytes()!=original:raise ValueError('Author source changed: '+name)
        authored[name]=sha256(vendor/name)
    if authored['mmdet/models/detectors/grounding_dino.py']!=SOURCE_SHA:raise ValueError('Official REC helper hash differs')
    import transformers
    installed={}
    package=Path(transformers.__file__).parent
    for name in ['models/mm_grounding_dino/modeling_mm_grounding_dino.py','models/mm_grounding_dino/configuration_mm_grounding_dino.py','models/swin/modeling_swin.py','models/grounding_dino/image_processing_grounding_dino.py','models/grounding_dino/processing_grounding_dino.py','models/bert/modeling_bert.py']:
        path=package/name;installed[str(path.relative_to(ROOT))]=sha256(path)
    nltk_assets={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'.cache/llmdet_rec/nltk_data').rglob('*') if p.is_file() and p.suffix!='.pyc'}
    names=['scripts/evaluate_llmdet_rgbt.py','scripts/llmdet_rgbt_runtime.py','scripts/llmdet_rgbt_bootstrap.py','scripts/custom_tasks/llmdet_rgbt.sh','scripts/custom_tasks/common.sh','scripts/evaluate_llmdet_rec.py','scripts/evaluate_llmdet_thermal_zenith.py','scripts/llmdet_rec_runtime.py','scripts/llmdet_thermal_runtime_zenith.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='iSEE-Laboratory/llmdet_large',revision=WEIGHT_REVISION,official_asset_sha256=assets,asset_metadata=metadata,author_commit=commit,author_source_sha256=authored,installed_model_source_sha256=installed,nltk_assets_sha256=nltk_assets,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='ALL five native image backbone/projection levels flattened raw A+B BEFORE first joint encoder; one native text encoding, positions/masks once; subsequent vision AND text jointly updated',
        input_policy='original RGB / original uint8 T first channel repeat3; current author Pillow FixScaleResize800/1333 + checkpoint image-only processor do_resize=False; no external warp',
        task=PROMPT,expression_policy='native original case/whitespace, append period+space only when not endswith period; author NLTK subject-token map',precision='native FP32 no autocast',
        selection='author subject-token sigmoid mean / top30 / normalized clamp / author spatial rerank / top1; no GT choice or box union',
        forward_parity='current official HF Swin-L conversion; author MMDetection numerical/paper Swin-T-only-p5 equivalence NOT asserted',
        metrics='original floating xywh GT; FP32 continuous IoU>=.5/.7; invalids misses',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','numpy','nltk']},single_process=True,scope='project frozen RGB-T adaptation, not author-native RGB-T')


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
            from llmdet_rgbt_runtime import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                component_dtypes={name:str(next(component.parameters()).dtype) for name,component in [('backbone',predictor.core.backbone),('projection',predictor.core.input_proj_vision),('text',predictor.core.text_backbone),('encoder',predictor.core.encoder),('decoder',predictor.core.decoder)]},
                loading='unchanged current Runtime rejects every missing/unexpected/mismatched/error key',actual_gpu_count=1,distributed=False))
            print('LLMDet-L RGB-T loaded: frozen all FIVE image projection levels raw A+B before native joint encoder / original author REC subject-mean top30 spatial top1 / FP32; single process',flush=True)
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
    print('LLMDet-L RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
