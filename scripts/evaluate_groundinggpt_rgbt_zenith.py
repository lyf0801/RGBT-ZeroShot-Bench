#!/usr/bin/env python3
"""Latest author-REC GroundingGPT single-GPU RGB-T raw projected A+B."""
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
from rec_prompts_and_boxes import SPECS,task_prompt,groundinggpt_boxes,GROUNDINGGPT_AUTHOR_TASK
from rec_evaluation import seed_for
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


def verify_rows(rows, expected, path):
    validate_prefix(rows,expected,IDENTITY_FIELDS,path)
    for row in rows:
        if row.get('query') != task_prompt(row['caption'],'groundinggpt'):
            raise ValueError('Cached author task differs')
        if row.get('sample_seed') != seed_for('groundinggpt',row['dataset'],row['split'],row['index'],row['caption']):
            raise ValueError('Cached native per-sample seed differs')
        decoded = groundinggpt_boxes(row['author_postprocessed_response'],row['width'],row['height'])
        if any(row.get(k)!=v for k,v in decoded.items()):
            raise ValueError('Cached native coordinate decoding differs')
        audit = row.get('fusion_audit',{})
        if row.get('fusion') != 'A+B' or not all(audit.get(k) for k in ['raw_sum_exact','language_image_slots_exact','nonimage_slots_native']):
            raise ValueError('Cached raw fusion/consumer evidence absent')
        score = float(box_iou_float32(row['pred_xyxy'],row['gt_xyxy'])) if row['pred_xyxy'] is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:
            raise ValueError('Cached FP32 IoU differs')


def protocol(args, annotations):
    integrities={};weights={};assets={}
    for name in ['groundinggpt-7b','clip-vit-large-patch14-336','bert-base-uncased-config']:
        directory=ROOT/'checkpoints'/name
        integrity=json.loads((directory/'integrity_verified.json').read_text())
        if name=='groundinggpt-7b' and (integrity['repo'],integrity['revision'])!=(SPECS['groundinggpt']['repo'],SPECS['groundinggpt']['revision']):
            raise ValueError('Unexpected official GroundingGPT checkpoint')
        for n,h in integrity['sha256'].items():
            actual=sha256(directory/n)
            if actual!=h:raise ValueError('Checkpoint checksum mismatch: '+name+'/'+n)
            weights[name+'/'+n]=actual
        assets.update({name+'/'+p.name:sha256(p) for p in directory.iterdir() if p.is_file() and p.suffix not in ['.bin','.safetensors']})
        integrities[name]=integrity
    shards=set(json.loads((args.model/'pytorch_model.bin.index.json').read_text())['weight_map'].values())
    if not shards.issubset(integrities['groundinggpt-7b']['sha256']):raise ValueError('Incomplete official shard manifest')
    for n in ['imagebind_huge.pth','eva_vit_g.pth']:
        file=ROOT/'checkpoints/groundinggpt-aux'/n
        expected=json.loads(file.with_suffix('.pth.integrity.json').read_text())['sha256']
        if sha256(file)!=expected:raise ValueError('Auxiliary checksum mismatch: '+n)
        weights['groundinggpt-aux/'+n]=expected
    names=['scripts/evaluate_groundinggpt_rgbt_zenith.py','scripts/groundinggpt_rgbt_runtime_zenith.py',
           'scripts/custom_tasks/groundinggpt_rgbt_zenith.sh','scripts/custom_tasks/common.sh',
           'scripts/groundinggpt_runtime.py','scripts/rec_prompts_and_boxes.py',
           'scripts/rec_evaluation.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py']
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/'vendor/GroundingGPT').rglob('*.py'))]
    import transformers
    source=Path(transformers.__file__).parent
    native_names=[source/'modeling_utils.py',source/'modeling_outputs.py',source/'generation/utils.py',source/'models/llama/modeling_llama.py',source/'models/clip/modeling_clip.py',source/'models/clip/image_processing_clip.py']
    return dict(version=1,model=SPECS['groundinggpt']['repo'],revision=SPECS['groundinggpt']['revision'],input_modality='RGB+T',
        fusion='raw complete native CLIP336(-2 patch)+mm_vision_projector RGB+T before native Llama image slots',fusion_operator='A+B',
        weights_sha256=weights,asset_sha256=assets,integrities=integrities,
        source_sha256={n:sha256(ROOT/n) for n in names},native_library_source_sha256={str(p.relative_to(source)):sha256(p) for p in native_names},
        prompt=GROUNDINGGPT_AUTHOR_TASK,expression_policy='verbatim',native_spec=SPECS['groundinggpt'],
        precision='native BF16 model+CLIP; author FP16 input, no new cast',generation=SPECS['groundinggpt']['generation'],
        generation_provenance='Unchanged latest single-modal author CLI generation defaults; not asserted as paper REC-specific hyperparameters',
        seeds='same latest single-modal sha256([2026,groundinggpt,dataset,split,index,verbatim_caption])[:4] big endian',
        preprocessing='native load_image_square mean-colour integer padding + CLIP336 for each original-size input; T uint8 first channel repeated3',
        decoding='author postprocess_output integer-square rounding -> undo integer padding -> round3 normalized/clip -> original pixels; exactly one valid final box',
        metrics='latest singlemodal float GT xywh->xyxy and FP32 continuous IoU>=.5/.7',
        annotations=annotations,datasets=args.datasets,splits=args.splits,limit=args.limit,data_root=str(args.data_root.resolve()),
        runtime_versions={n:importlib.metadata.version(n) for n in ['torch','transformers','torchvision','Pillow']},
        single_process=True,scope='Project frozen-weight RGB-T adaptation, not author-native RGB-T')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    home=Path(os.environ.get('ZENITH_HOME',str(ROOT.parents[1])));data=home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--model',type=Path,default=ROOT/'checkpoints/groundinggpt-7b')
    p.add_argument('--data-root',type=Path,default=data/'image_data');p.add_argument('--split-root',type=Path,default=data/'ref_data_shuffled')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true')
    args=p.parse_args();args.home=home
    if args.model.resolve()!=(ROOT/'checkpoints/groundinggpt-7b').resolve():p.error('Only pinned official checkpoint supported')
    if args.limit is not None and args.limit<=0:p.error('--limit must be positive')
    if args.limit is not None and args.output.name=='full':p.error('Diagnostic cannot write full')
    if args.log_interval<=0:p.error('--log-interval must be positive')
    if len(set(args.datasets))!=len(args.datasets) or len(set(args.splits))!=len(args.splits):p.error('Duplicate datasets/splits')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):p.error('Singlemodal outputs protected')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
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
            from groundinggpt_rgbt_runtime_zenith import Runtime
            predictor=Runtime(args.model,args.device)
            core=predictor.model.get_model();vision=core.vision_tower[0]
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,
                model_dtype=str(predictor.model.dtype),vision_dtype=str(vision.dtype),processor=predictor.processor.to_dict(),
                model_generation_config=predictor.model.generation_config.to_dict(),generation=SPECS['groundinggpt']['generation'],
                registered_parameters=sum(x.numel() for x in predictor.model.parameters()),unregistered_clip_parameters=sum(x.numel() for x in vision.parameters()),
                trainable_parameters=sum(x.numel() for x in predictor.model.parameters() if x.requires_grad)+sum(x.numel() for x in vision.parameters() if x.requires_grad),
                loading=predictor.loading,actual_gpu_count=1,distributed=False))
            print('GroundingGPT RGB-T loaded: frozen native CLIP336+projector A+B; latest author REC/BF16/sampled0.2/512; single process',flush=True)
        start=time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for meta in expected[len(rows):]:
                rgb_path,t_path=paths[meta['filename']]
                with Image.open(rgb_path) as image:rgb_pixels=np.asarray(image.convert('RGB'));w,h=image.size
                thermal,mode=read_thermal(t_path)
                seed=seed_for('groundinggpt',ds,sp,meta['index'],meta['caption'])
                torch.cuda.synchronize(args.device);t0=time.perf_counter()
                result=predictor(rgb_path,thermal,meta['caption'],seed)
                torch.cuda.synchronize(args.device);elapsed=time.perf_counter()-t0
                pred=result['pred_xyxy'];iou=float(box_iou_float32(pred,meta['gt_xyxy'])) if pred is not None else 0.
                row=dict(meta,**result,dataset=ds,split=sp,sample_seed=seed,iou=iou,width=w,height=h,thermal_mode=mode,
                    rgb_pixels_sha256=hashlib.sha256(rgb_pixels.tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),predictor_seconds=elapsed,fusion='A+B')
                verify_rows([row],[meta],path);append_row(stream,row);rows.append(row)
                if len(rows)==1:atomic_json(args.output/'first_fusion_audit.json',predictor.last_fusion_audit)
                if len(rows)==1 or len(rows)%args.log_interval==0 or len(rows)==len(expected):
                    m=summary(rows,full_n);print(f'{ds}/{sp} {len(rows)}/{len(expected)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-start:.1f}s',flush=True)
        metrics.setdefault(ds,{})[sp]=summary(rows,full_n,len(expected));count+=len(rows);atomic_json(args.output/'metrics.json',metrics)
    atomic_json(args.output/'complete.json',dict(selected_complete=True,complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),records=count,actual_gpu_count=1,single_process=True,protocol_sha256=sha256(spec_path)))
    print('GroundingGPT RGB-T selected splits complete',flush=True)

if __name__=='__main__':main()
