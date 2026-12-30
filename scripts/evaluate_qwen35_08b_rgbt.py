#!/usr/bin/env python3
"""Aligned Qwen3.5-0.8B strict-single-JSON-box single-GPU RGB+T raw visual-feature evaluation."""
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
from qwen35_08b_rgbt_runtime import build_prompt,chat_prompt
from qwen_rec_io import decode_single_box,TASK_PROMPT,SINGLE_BOX_POLICY
CHECKPOINT=ROOT/'checkpoints/qwen3.5-0.8b'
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
        if row.get('input_phrase')!=row['caption'] or row.get('task_prompt')!=build_prompt(row['caption']) or row.get('prompt')!=build_prompt(row['caption']) or row.get('actual_chat_prompt')!=chat_prompt(row['caption']):raise ValueError('Retained verbatim expression/prompt differs')
        parsed=decode_single_box(row['response'],row['width'],row['height'],'normalized_0_1000_original_image')
        if row.get('truncated'):parsed.update(pred_xyxy=None,parse_error='generation_length_limit')
        if any(row.get(k)!=v for k,v in parsed.items()):raise ValueError('Retained single-box JSON geometry differs')
        if row.get('output_tokens')!=len(row.get('response_token_ids',[])) or row['truncated']!=(row['output_tokens']>=256):raise ValueError('Generation length fields differ')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','actual_language_inputs_exact','nonimage_slots_native','native_mrope_positions_exact','native_attention_mask_exact','actual_first_decoder_inputs_exact','native_hybrid_cache_order_exact']):raise ValueError('Actual fused consumer evidence missing')
        if any(audit.get(k)!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls','first_decoder_prefill_calls','first_full_attention_prefill_calls']):raise ValueError('Native encoder/prefill counts differ')
        grid=row.get('image_grid_thw');shape=audit.get('feature_shape')
        if not grid or shape!=[int(np.prod(grid[0]))//4,1024] or audit.get('single_image_grid')!=grid or audit.get('vision_blocks')!=12:raise ValueError('Native projected grid/shape differs')
        if audit.get('feature_dtype')!='torch.bfloat16' or audit.get('prefill_tokens')!=row['input_tokens'] or audit.get('cache_initial_length')!=0:raise ValueError('Native precision/cache differs')
        if audit.get('hybrid_language_layers')!=24 or audit.get('linear_attention_layers')!=18 or audit.get('full_attention_layers')!=6:raise ValueError('Native hybrid language layout differs')
        geometry=row['input_geometry']
        if geometry['image_grid_thw']!=grid or geometry['original_size']!=[row['width'],row['height']] or geometry['input_tokens']!=row['input_tokens'] or geometry['model_input_width']!=int(grid[0][2])*16 or geometry['model_input_height']!=int(grid[0][1])*16:raise ValueError('Native input geometry differs')
        pred=row['pred_xyxy'];score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    import transformers
    D=ROOT/'configs/references/qwen35_08b';manifest=json.loads((D/'official_api.json').read_text())
    if manifest['id']!='Qwen/Qwen3.5-0.8B' or manifest['sha']!='2fc06364715b967f1860aea9cf38778875588b17':raise ValueError('Official checkpoint revision differs')
    entries={x['rfilename']:x for x in manifest['siblings']};assets={}
    selected=sorted(n for n in entries if (CHECKPOINT/n).is_file() and n not in ['.gitattributes','LICENSE','README.md'])
    for name in selected:
        p=CHECKPOINT/name;entry=entries[name];digest=sha256(p)
        if p.stat().st_size!=entry['size']:raise ValueError('Official asset size differs '+name)
        if entry.get('lfs'):
            if digest!=entry['lfs']['sha256']:raise ValueError('Official LFS SHA differs '+name)
        elif hashlib.sha1(f'blob {p.stat().st_size}\0'.encode()+p.read_bytes()).hexdigest()!=entry['blobId']:raise ValueError('Official Git blob differs '+name)
        assets[str(p.relative_to(ROOT))]=digest
    index_path=CHECKPOINT/'model.safetensors.index.json'
    weights=set(json.loads(index_path.read_text())['weight_map'].values()) if index_path.exists() else {'model.safetensors'}
    if len(weights)!=1 or any(str((CHECKPOINT/n).relative_to(ROOT)) not in assets for n in weights):raise ValueError('All fixed official weight assets required')
    installed={}
    base=Path(transformers.__file__).parent
    for folder in ['models/qwen3_5','models/qwen3_vl','models/qwen2_vl','generation','modeling_utils.py','masking_utils.py','vision_utils.py','cache_utils.py']:
        p=base/folder
        for x in [p] if p.is_file() else p.glob('*.py'):installed[str(x.relative_to(ROOT))]=sha256(x)
    names=['scripts/evaluate_qwen35_08b_rgbt.py','scripts/qwen35_08b_rgbt_runtime.py','scripts/qwen35_08b_rgbt_bootstrap.py','scripts/qwen35_08b_rgbt_dependencies.py','scripts/custom_tasks/qwen35_08b_rgbt.sh','scripts/custom_tasks/common.sh','scripts/evaluate_qwen.py','scripts/qwen_rec_io.py','scripts/qwen35_rec_adapter.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model=manifest['id'],revision=manifest['sha'],asset_sha256=assets,official_manifest_sha256=sha256(D/'official_api.json'),installed_model_source_sha256=installed,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='same frozen complete native12block vision+merger raw A+B before language image scatter',
        input_policy='original RGB / stored uint8 T channel0 repeat3; direct native default FAST AutoProcessor.apply_chat_template tokenizeTrue; no qwen_vl_utils preliminary resize',expression_policy='verbatim expression',prompt=TASK_PROMPT,prompt_provenance='single-target REC prompt adapted for this benchmark',
        coordinate_system='normalized_0_1000_original_image',coordinate_provenance='retained aligned Qwen3.5 normalized0..1000 definition; project single-target task',coordinate_source=__import__('qwen35_rec_adapter').NATIVE_COORDINATE_SOURCE,chat_template_kwargs={'enable_thinking':False},selection=SINGLE_BOX_POLICY,generation=dict(do_sample=False,num_beams=1,max_new_tokens=256,use_cache=True),seed=1234,
        precision='native dtype auto mixed BF16/internal FP32, unquantized original SDPA and native hybrid attention; no model-wide dtype cast',metrics='original float xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','numpy','accelerate']},single_process=True,scope='project frozen RGB-T feature addition preserving retained aligned Qwen38 REC; not native author RGB-T')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('ZENITH_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--max-memory-gib',type=float);p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true')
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
    if not args.check_only:
        torch.cuda.set_device(torch.device(args.device))
        if args.max_memory_gib is not None:
            if args.max_memory_gib<=0:p.error('--max-memory-gib must be positive')
            torch.cuda.set_per_process_memory_fraction(min(args.max_memory_gib*1024**3/torch.cuda.get_device_properties(args.device).total_memory,1.),torch.device(args.device))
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
            from qwen35_08b_rgbt_runtime import Runtime
            predictor=Runtime(args.device)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                native_ignored_unexpected_key_patterns=list(predictor.model._keys_to_ignore_on_load_unexpected or []),model_class=type(predictor.model).__name__,parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                loading=predictor.loading,attention='retained native BF16 SDPA both vision and language',actual_gpu_count=1,distributed=False))
            print('Qwen3.5-0.8B RGB-T loaded: frozen complete12block vision+merger A+B, retained aligned native fast processor/nonthinking/SDPA/hybrid cache/greedy256; one GPU',flush=True)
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
    print('Qwen3.5-0.8B RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
