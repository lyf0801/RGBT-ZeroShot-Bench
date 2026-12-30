#!/usr/bin/env python3
"""Aligned Qwen3-VL strict-single-JSON-box RGB+T protocol and prediction validation."""
from collections import Counter
import hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from datasets.rgbt_grounding import split_path
from rexseek_resume import validate_prefix
from verify_mllm_zero_shot import box_iou_float32
from qwen3vl_4b_rgbt_runtime import build_prompt,chat_prompt
from qwen_rec_io import decode_single_box,TASK_PROMPT,SINGLE_BOX_POLICY
CHECKPOINT=ROOT/'checkpoints/qwen3-vl-4b-instruct'
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
IDENTITY_FIELDS=('dataset','split','index','filename','caption','gt_xyxy','input_modality')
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
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','actual_language_inputs_exact','nonimage_slots_native','native_mrope_positions_exact','native_attention_mask_exact','actual_first_decoder_inputs_exact']):raise ValueError('Actual fused consumer evidence missing')
        if any(audit.get(k)!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls','first_decoder_prefill_calls']):raise ValueError('Native encoder/prefill counts differ')
        grid=row.get('image_grid_thw');shape=audit.get('feature_shape')
        if not grid or shape!=[int(np.prod(grid[0]))//4,2560] or audit.get('single_image_grid')!=grid or audit.get('vision_blocks')!=24:raise ValueError('Native projected grid/shape differs')
        if audit.get('feature_dtype')!='torch.bfloat16' or audit.get('prefill_tokens')!=row['input_tokens'] or audit.get('cache_initial_length')!=0:raise ValueError('Native precision/cache differs')
        if audit.get('deepstack_calls')!=3 or audit.get('deepstack_visual_indexes')!=[5,11,17] or audit.get('deepstack_shapes')!=[shape]*3 or not audit.get('all_deepstack_raw_sum_exact') or not audit.get('deepstack_language_bundle_exact') or audit.get('deepstack_actual_updates_exact')!=[True]*3 or audit.get('deepstack_nonvisual_slots_unchanged')!=[True]*3:raise ValueError('All native DeepStack injections required')
        geometry=row['input_geometry']
        if geometry['image_grid_thw']!=grid or geometry['original_size']!=[row['width'],row['height']] or geometry['input_tokens']!=row['input_tokens'] or geometry['model_input_width']!=int(grid[0][2])*16 or geometry['model_input_height']!=int(grid[0][1])*16:raise ValueError('Native input geometry differs')
        pred=row['pred_xyxy'];score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    import transformers
    D=ROOT/'configs/references/qwen3vl_4b';manifest=json.loads((D/'official_api.json').read_text())
    if manifest['id']!='Qwen/Qwen3-VL-4B-Instruct' or manifest['sha']!='ebb281ec70b05090aa6165b016eac8ec08e71b17':raise ValueError('Official checkpoint revision differs')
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
    if len(weights)!=2 or any(str((CHECKPOINT/n).relative_to(ROOT)) not in assets for n in weights):raise ValueError('All fixed official weight assets required')
    installed={}
    base=Path(transformers.__file__).parent
    for folder in ['models/qwen3_vl','generation','modeling_utils.py','masking_utils.py']:
        p=base/folder
        for x in [p] if p.is_file() else p.glob('*.py'):installed[str(x.relative_to(ROOT))]=sha256(x)
    names=['scripts/evaluate_qwen3vl_4b_rgbt.py','scripts/qwen3vl_4b_rgbt_runtime.py','scripts/qwen_rgbt_bootstrap.py','scripts/qwen_rgbt_parallel.py','scripts/custom_tasks/qwen3vl_4b_rgbt_zenith.sh','scripts/custom_tasks/qwen_rgbt_zenith_common.sh','scripts/evaluate_qwen.py','scripts/qwen_rec_io.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=2,model=manifest['id'],revision=manifest['sha'],asset_sha256=assets,official_manifest_sha256=sha256(D/'official_api.json'),installed_model_source_sha256=installed,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='same frozen complete native24block vision+main and all3 DeepStack mergers raw A+B before language image scatter',
        input_policy='original RGB / stored uint8 T channel0 repeat3; direct native slow AutoProcessor.apply_chat_template tokenizeTrue; no qwen_vl_utils preliminary resize',expression_policy='verbatim expression',prompt=TASK_PROMPT,prompt_provenance='single-target REC prompt adapted for this benchmark',
        coordinate_system='normalized_0_1000_original_image',selection=SINGLE_BOX_POLICY,generation=dict(do_sample=False,num_beams=1,max_new_tokens=256,use_cache=True),seed=1234,
        precision='torch.bfloat16, unquantized original SDPA both vision/language',metrics='original float xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),scope='project frozen RGB-T feature addition preserving retained aligned Qwen3-VL-4B REC; not native author RGB-T')
