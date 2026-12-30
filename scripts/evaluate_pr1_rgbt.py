#!/usr/bin/env python3
"""Author-template PR1 final-box single-GPU RGB+T raw visual-feature evaluation."""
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
from pr1_rgbt_runtime import build_prompt,chat_prompt,parse_response
CHECKPOINT=ROOT/'checkpoints/pr1-grounding'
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
            prompts=[build_prompt(str(r[3])) for r in selected]
            expected=[dict(dataset=ds,split=sp,index=i,filename=str(r[0]),caption=caption(r),gt_xyxy=gt_box(r),input_modality='RGB+T',task_prompt=prompts[i]) for i,r in enumerate(selected)]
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
    validate_prefix(rows,expected,IDENTITY_FIELDS+('task_prompt',),path)
    for row in rows:
        if row.get('input_phrase')!=row['caption'] or row.get('task_prompt')!=build_prompt(row['caption']) or row.get('prompt')!=chat_prompt(row['caption']):raise ValueError('Author original expression/prompt differs')
        parsed=parse_response(row['response'],row['width'],row['height'])
        if any(row.get(k)!=v for k,v in parsed.items()):raise ValueError('Author parser/geometry differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','actual_language_inputs_exact','nonimage_slots_native','native_mrope_positions_exact']):raise ValueError('Actual fused consumer evidence missing')
        if any(audit.get(k)!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls']):raise ValueError('Native encoder counts differ')
        grid=row.get('image_grid_thw');shape=audit.get('feature_shape')
        if not grid or shape!=[int(np.prod(grid[0]))//4,1536] or audit.get('single_image_grid')!=grid or audit.get('vision_blocks')!=32:raise ValueError('Native projected grid/shape differs')
        if audit.get('feature_dtype')!='torch.bfloat16' or audit.get('prefill_tokens')!=row['input_tokens'] or audit.get('native_language_prefill_calls',0)<1:raise ValueError('Native precision/consumer differs')
        pred=row['pred_xyxy'];score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    import vllm,transformers,subprocess
    D=ROOT/'configs/references/pr1';manifest=json.loads((D/'official_api.json').read_text())
    if manifest['id']!='Kangheng/PR1-Qwen2-VL-2B-Grounding' or manifest['sha']!='5188f825279a9c11a212678f35baf12631b55070':raise ValueError('Official checkpoint revision differs')
    entries={x['rfilename']:x for x in manifest['siblings']};assets={}
    selected=['model.safetensors','config.json','preprocessor_config.json','tokenizer_config.json','added_tokens.json','generation_config.json','chat_template.json','merges.txt','special_tokens_map.json','tokenizer.json','vocab.json']
    for name in selected:
        p=CHECKPOINT/name;entry=entries[name];digest=sha256(p)
        if p.stat().st_size!=entry['size']:raise ValueError('Official asset size differs '+name)
        if entry.get('lfs'):
            if digest!=entry['lfs']['sha256']:raise ValueError('Official LFS SHA differs '+name)
        elif hashlib.sha1(f'blob {p.stat().st_size}\0'.encode()+p.read_bytes()).hexdigest()!=entry['blobId']:raise ValueError('Official Git blob differs '+name)
        assets[str(p.relative_to(ROOT))]=digest
    vendor=ROOT/'vendor/PR1';commit='e0b4b2cdb4e2207beb8945bff60c8917a4d6dc38';author='eval/evaluate_grounding.py'
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=vendor,text=True).strip()!=commit or (vendor/author).read_bytes()!=subprocess.check_output(['git','show',commit+':'+author],cwd=vendor):raise ValueError('Official PR1 evaluation source differs')
    installed={}
    for base,folders in [(Path(vllm.__file__).parent,['model_executor/models/qwen2_vl.py','model_executor/models/qwen2.py','model_executor/layers/rotary_embedding/mrope.py','entrypoints/llm.py']),(Path(transformers.__file__).parent,['models/qwen2_vl','models/qwen2'])]:
        for folder in folders:
            p=base/folder
            for x in [p] if p.is_file() else p.glob('*.py'):installed[str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else str(x)]=sha256(x)
    names=['scripts/evaluate_pr1_rgbt.py','scripts/pr1_rgbt_runtime.py','scripts/custom_tasks/pr1_rgbt.sh','scripts/custom_tasks/common.sh','scripts/evaluate_pr1.py','scripts/evaluate_pr1_thermal_zenith.py','scripts/pr1_protocol.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py','scripts/pr1_runtime_shims/numba.py','vendor/PR1/eval/evaluate_grounding.py']
    return dict(version=1,model=manifest['id'],revision=manifest['sha'],asset_sha256=assets,official_manifest_sha256=sha256(D/'official_api.json'),installed_model_source_sha256=installed,author_commit=commit,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='same frozen original vLLM32block Qwen2-VL vision+merger raw A+B, public native precomputed image embeddings + original single image grid before language',
        input_policy='original RGB / stored uint8 T channel0 repeat3; original AutoProcessor/process_vision_info dynamic native resolution no overrides',
        expression_policy='verbatim expression',prompt=build_prompt('{expression}'),generation=dict(temperature=0,repetition_penalty=1.05,max_tokens=512,skip_special_tokens=False),
        sampler_backend=dict(vllm_use_flashinfer_sampler=os.environ.get('VLLM_USE_FLASHINFER_SAMPLER','1'),
                             reason='Match the dedicated PR1 thermal environment and its FlashInfer sampler backend'),
        precision='original vLLM0.10.2 auto/unquantized BF16',engine_scheduling='original memory utilization0.7; only prefix caching disabled for complete per-request consumer audit; no attention/kernel switch',selection='original author parser precedence and box_start normalized1000 or native pixels via int(x*1000); no union or GT selection',metrics='original int xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','numpy','vllm','qwen-vl-utils']},single_process=True,scope='project frozen RGB-T feature addition preserving original PR1 REC; not native author RGB-T')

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
        if previous!=spec:
            differences=', '.join(k for k in set(previous)|set(spec) if previous.get(k)!=spec.get(k))
            raise ValueError('Protocol mismatch: '+differences)
    else:
        if list(args.output.rglob('*_predictions.jsonl')):raise ValueError('Predictions without protocol')
        atomic_json(spec_path,spec)
    predictor=None;metrics={};count=0
    for ds,sp,records,expected,full_n in plans:
        path=args.output/ds/f'{sp}_predictions.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        rows=read_rows(path,repair_tail=False);verify_rows(rows,expected,path)
        print(f'{ds}/{sp}: resuming {len(rows)}/{len(expected)}',flush=True)
        if len(rows)<len(expected) and predictor is None:
            from pr1_rgbt_runtime import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=predictor.loading['parameters'],trainable_parameters=predictor.loading['trainable_parameters'],
                loading=predictor.loading,attention='unchanged original vLLM auto attention; prefixcache disabled solely for audit',actual_gpu_count=1,distributed=False))
            print('PR1 RGB-T loaded: frozen native vLLM32block vision+merger A+B, original dynamic REC/greedy512; one GPU executor',flush=True)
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
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',result['fusion_audit'])
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(expected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('PR1 RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
