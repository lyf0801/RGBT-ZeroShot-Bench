#!/usr/bin/env python3
"""ObjEmbed native single-GPU RGB+T raw visual-feature evaluation."""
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
from objembed_rgbt_runtime import COMMIT,REVISION,PROPOSER_SHA
from objembed_protocol import text_prompt,validate_selection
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
            expected=[dict(dataset=ds,split=sp,index=i,filename=str(r[0]),caption=caption(r),gt_xyxy=gt_box(r),input_modality='RGB+T') for i,r in enumerate(selected)]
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
        if row.get('input_phrase')!=row['caption'] or row.get('task_prompt')!=text_prompt(row['caption']):raise ValueError('Native expression/task differs')
        selected=validate_selection(row)
        if any(row.get(k)!=v for k,v in selected.items()):raise ValueError('Native REC top1 differs')
        audit=row.get('fusion_audit',{})
        required=['proposer_raw_sum_exact','proposer_head_inputs_exact']
        if row['candidate_boxes']:required+=['raw_sum_exact','actual_language_inputs_exact','preserved_text_global_quality_tokens','single_coordinate_encoding']
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in required):raise ValueError('Complete fused paths/consumer evidence missing')
        if row['candidate_boxes'] and any(audit.get(k)!=v for k,v in dict(image_language_calls=1,thermal_language_calls=0,rgb_visual_calls=1,thermal_visual_calls=1,deepstack_levels=3).items()):raise ValueError('Native call counts differ')
        pred=row['pred_xyxy'];score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    import subprocess
    folder=ROOT/'checkpoints/objembed-4b';manifest=json.loads((folder/'integrity_verified.json').read_text())
    if manifest['repo']!='fushh7/ObjEmbed-4B' or manifest['revision']!=REVISION:raise ValueError('Official fixed revision differs')
    expected=set(json.loads((folder/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(manifest['sha256']):raise ValueError('Incomplete model shard manifest')
    assets={}
    for path in folder.iterdir():
        if path.is_file():
            digest=sha256(path);assets[str(path.relative_to(ROOT))]=digest
            if path.name in manifest['sha256'] and digest!=manifest['sha256'][path.name]:raise ValueError('Official artifact digest differs '+str(path))
    proposer=ROOT/'checkpoints/wedetect-base-uni/wedetect_base_uni.pth'
    digest=sha256(proposer)
    if digest!=PROPOSER_SHA:raise ValueError('Official Base-Uni weights differ')
    assets[str(proposer.relative_to(ROOT))]=digest
    vendor=ROOT/'vendor/ObjEmbed';commit=COMMIT
    pinned={'README.md': 'fa1e2b4147aff70a364171bf869d68e19293c93c8ce997c5da7ce3e2c2ace72b', 'infer_objembed.py': 'd0bf69eeb113c67af725f18d999c9cdcef483822147119571905b93274a804b8', 'generate_proposal.py': '899d38faf0d532ab24b34beaa3078cd1a467dd37db52470972f7551257ef6398', 'models/qwen3vl_objembed.py': '66c08e93fab5789e19c9331e20e2afab7fd125da48ee49b0fd6526d5b4be2d79', 'models/vision_process.py': '77d9eb6e98a401f5aba8c25c133d646a24f7ce059669ecb3710ad31b22d498ee'}
    author={}
    for name,expected_sha in pinned.items():
        digest=sha256(vendor/name)
        if digest!=expected_sha:raise ValueError('Author pinned source differs '+name)
        author[name]=digest
    import transformers
    installed={str(p.relative_to(ROOT)):sha256(p) for p in (Path(transformers.__file__).parent/'models/qwen3_vl').glob('*.py')}
    names=['scripts/evaluate_objembed_rgbt.py','scripts/objembed_rgbt_runtime.py','scripts/objembed_rgbt_bootstrap.py','scripts/custom_tasks/objembed_rgbt.sh','scripts/custom_tasks/common.sh','scripts/objembed_runtime.py','scripts/objembed_protocol.py','scripts/evaluate_objembed.py','scripts/evaluate_objembed_thermal_zenith.py','scripts/objembed_thermal_runtime_zenith.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=1,model='ObjEmbed-4B + WeDetect-Base-Uni',checkpoint=manifest,asset_sha256=assets,author_commit=commit,author_source_sha256=author,installed_model_source_sha256=installed,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='complete Base-Uni backbone+neck three levels before native proposal head; common boxes; complete ObjEmbed image/ROI projector and ALL three DeepStack appearance levels before original language; single coordinate/quality token copies',
        input_policy='original RGB / stored uint8 T firstchannel repeat3; author proposer640 and native dynamic patch16 processor',expression_policy='original verbatim expression; native image-prompt and text-only query templates',prompt=text_prompt('{expression}'),
        generation=None,precision='unchanged current singlemodal BF16 ObjEmbed/ROI boxes; FP32 proposer/proposal boxes/returned quality',
        selection='sigmoid(normalized similarity*exp(logit_scale)+bias) times sigmoid(native predicted IoU), original CPU first argmax top1; no union or GT choice',metrics='original integer-truncated xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','transformers','Pillow','numpy','torchvision','flash-attn']},single_process=True,scope='project frozen RGB-T adaptation, not author-native RGB-T')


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
            from objembed_rgbt_runtime import Runtime
            predictor=Runtime(args.device,args.output)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                proposer_parameters=sum(p.numel() for p in predictor.detector.parameters()),proposer_trainable_parameters=sum(p.numel() for p in predictor.detector.parameters() if p.requires_grad),
                loading=predictor.loading,attention='native FlashAttention2',actual_gpu_count=1,distributed=False))
            print('ObjEmbed RGB-T loaded: frozen Base-Uni three-level A+B, shared boxes; complete image/ROI/DeepStack A+B before native language; native top1 REC; single process',flush=True)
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
    print('ObjEmbed RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
