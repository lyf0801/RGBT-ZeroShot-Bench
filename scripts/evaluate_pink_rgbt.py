#!/usr/bin/env python3
"""Author-template PINK final-box single-GPU RGB+T raw visual-feature evaluation."""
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
from pink_rgbt_runtime import build_prompts,parse_response
CHECKPOINT=ROOT/'checkpoints/pink-refcoco'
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
            prompts=build_prompts([str(r[3]) for r in selected],seed=0)
            expected=[dict(dataset=ds,split=sp,index=i,filename=str(r[0]),caption=caption(r),gt_xyxy=gt_box(r),input_modality='RGB+T',prompt=prompts[i]) for i,r in enumerate(selected)]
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
    validate_prefix(rows,expected,IDENTITY_FIELDS+('prompt',),path)
    for row in rows:
        if row.get('input_phrase')!=row['caption'] or row.get('task_prompt')!=row['prompt']:raise ValueError('Author original expression/prompt sequence differs')
        parsed=parse_response(row['response'],row['width'],row['height'])
        if any(row.get(k)!=v for k,v in parsed.items()):raise ValueError('Author regex/geometry differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','actual_language_inputs_exact','nonimage_slots_native','native_positions_equal','native_attention_mask_equal','actual_first_decoder_inputs_exact','actual_first_decoder_positions_exact']):raise ValueError('Actual fused consumer evidence missing')
        if any(audit.get(k)!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls','first_decoder_prefill_calls']):raise ValueError('Native encoder/consumer counts differ')
        if audit.get('feature_shape')!=[1,256,4096] or audit.get('feature_dtype')!='torch.float32' or audit.get('language_dtype')!='torch.float16':raise ValueError('Native projected shape/mixed precision differs')
        pred=row['pred_xyxy'];score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    D=ROOT/'configs/references/pink';assets={};manifests={}
    def verify(name,folder,selected,repo,rev):
        source=D/(name+'_api.json');manifest=json.loads(source.read_text())
        if manifest['sha']!=rev or manifest['id']!=repo:raise ValueError('Pinned asset provenance differs '+name)
        entries={x['rfilename']:x for x in manifest['siblings']}
        for n in selected:
            entry=entries[n];p=ROOT/folder/n
            if p.stat().st_size!=entry['size']:raise ValueError('Official size differs '+str(p))
            digest=sha256(p)
            if entry.get('lfs'):
                if digest!=entry['lfs']['sha256']:raise ValueError('Official LFS SHA differs '+str(p))
            else:
                data=p.read_bytes()
                if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=entry['blobId']:raise ValueError('Official Git blob differs '+str(p))
            assets[str(p.relative_to(ROOT))]=digest
        manifests[name]=sha256(source)
    verify('pink_official','checkpoints/pink-refcoco',['added_tokens.json','config.json','generation_config.json','saved_parameters.pth','special_tokens_map.json','tokenizer.model','tokenizer_config.json'],'SY-Xuan/Pink_RefCOCO','e4b2335acebcf609dfc5f5c0466dc5850486b9d5')
    verify('base_official','checkpoints/llama2-7b-chat',['model-00001-of-00002.safetensors','model-00002-of-00002.safetensors'],'meta-llama/Llama-2-7b-chat-hf','f5db02db724555f92da89c216ac04704f23d4590')
    verify('base_mirror','checkpoints/llama2-7b-chat',['model.safetensors.index.json'],'NousResearch/Llama-2-7b-chat-hf','351844e75ed0bcbbe3f10671b3c808d2b83894ee')
    verify('clip_official','checkpoints/clip-vit-large-patch14',['config.json','preprocessor_config.json','pytorch_model.bin'],'openai/clip-vit-large-patch14','32bd64288804d66eefd0ccbe215aa642df71cc41')
    import transformers,subprocess
    package=Path(transformers.__file__).parent
    installed={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha256(p) for folder in ['models/llama','models/clip'] for p in (package/folder).glob('*.py')}
    vendor=ROOT/'vendor/Pink-official';commit='93a8048990348cb22a57ce48cf47a7c343b61d96'
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=vendor,text=True).strip()!=commit:raise ValueError('Author source revision differs')
    author={}
    for p in sorted((vendor/'pink').rglob('*.py')):
        name=str(p.relative_to(vendor))
        if p.read_bytes()!=subprocess.check_output(['git','show',commit+':'+name],cwd=vendor):raise ValueError('Author source differs '+name)
        author[name]=sha256(p)
    names=['scripts/evaluate_pink_rgbt.py','scripts/pink_rgbt_runtime.py','scripts/pink_rgbt_bootstrap.py','scripts/pink_rgbt_dependencies.py','scripts/custom_tasks/pink_rgbt.sh','scripts/custom_tasks/common.sh','scripts/evaluate_pink.py','scripts/evaluate_pink_thermal_zenith.py','scripts/pink_runtime.py','scripts/pink_protocol.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='SY-Xuan/Pink_RefCOCO',revision='e4b2335acebcf609dfc5f5c0466dc5850486b9d5',asset_sha256=assets,official_manifest_sha256=manifests,installed_model_source_sha256=installed,author_commit=commit,author_source_sha256=author,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='same frozen complete native CLIP+visionadapters/selected-2 patch tokens/mm_projector raw A+B BEFORE original Llama image insertion cast; native text/positions/mask/cache once',
        input_policy='original RGB / stored uint8 T channel0 repeat3; unchanged original224square PILbicubic/CLIPnormalization no padding',
        expression_policy='verbatim expression; original seeded per-split full VisualGrounding choice/unused GroundingCaption draw and llamav2 system256patch tokens',prompt='original build_prompts all selected records seed0 reset each split',generation=dict(do_sample=False,num_beams=1,temperature=0.7,max_new_tokens=1024),seed=0,
        precision='original loader FP16 Llama/lm_head; original CLIP/visionadapters/projector retained FP32; raw sum BEFORE native FP16 cast',selection='original author exactlyfour digit dot3decimal regex; normalized mapping to original width/height; no union or GT choice',metrics='original integer-truncated xywh GT; benchmark FP32 continuous IoU>=.5/.7 (not author inclusive pixels/strict greater)',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','numpy','accelerate','safetensors','sentencepiece']},single_process=True,scope='project frozen RGB-T feature addition preserving current author-derived RGB/T REC; not native author RGB-T')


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
    torch.manual_seed(0)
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
            from pink_rgbt_runtime import Runtime
            predictor=Runtime(args.device,args.output)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                loading=predictor.loading,attention='unchanged native Pink Llama/CLIP attention and mixed FP16/FP32',actual_gpu_count=1,distributed=False))
            print('PINK RGB-T loaded: frozen complete adapted CLIP224/selected-2/projector A+B before native Llama; original seeded author templates/greedy1024; single process',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in expected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as im:rgb=np.asarray(im.convert('RGB'));w,h=im.size
                thermal,mode=read_thermal(t_path)
                torch.cuda.synchronize(args.device);t0=time.perf_counter()
                result=predictor(rgb_path,thermal,meta['caption'],meta['prompt'])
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
    print('PINK RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
