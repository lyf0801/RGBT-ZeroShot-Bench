#!/usr/bin/env python3
"""Author-template OP-HRG final-box sample-parallel RGB+T raw visual-feature evaluation."""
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
from ophrg_rgbt_runtime import PROMPT,build_prompt,prepare_phrase,decode_boxes
CHECKPOINT=ROOT/'checkpoints/ophrg-qwen3vl4b'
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
        if row.get('input_phrase')!=prepare_phrase(row['caption']) or row.get('task_prompt')!=build_prompt(row['caption']) or row.get('prompt')!=build_prompt(row['caption']):raise ValueError('Author expression/task differs')
        pred,error=decode_boxes(row['response'],row['width'],row['height'],'')
        if row.get('pred_xyxy')!=pred or row.get('parse_error')!=error:raise ValueError('Author final-answer decoding differs')
        audit=row.get('fusion_audit',{})
        if row.get('fusion')!='A+B' or not all(audit.get(k) for k in ['raw_sum_exact','all_deepstack_raw_sum_exact','language_image_slots_exact','nonimage_slots_native','native_positions_equal','native_visual_mask_equal','deepstack_language_bundle_exact']):raise ValueError('Actual fused consumer evidence missing')
        if any(audit.get(k)!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls']) or audit.get('deepstack_calls')!=3:raise ValueError('Native encoder/consumer counts differ')
        if audit.get('feature_shape')!=[1024,2560] or audit.get('deepstack_shapes')!=[[1024,2560]]*3 or row.get('image_grid_thw')!=[[1,64,64]]:raise ValueError('Author1024 patch16 native layout differs')
        if audit.get('deepstack_actual_updates_exact')!=[True]*3 or audit.get('deepstack_nonvisual_slots_unchanged')!=[True]*3:raise ValueError('Actual DeepStack residual evidence missing')
        score=float(box_iou_float32(pred,row['gt_xyxy'])) if pred is not None else 0.
        if not math.isfinite(row.get('iou',float('nan'))) or abs(score-row['iou'])>1e-6:raise ValueError('Cached FP32 IoU differs')

def protocol(args,annotations):
    source=ROOT/'configs/references/ophrg/official_repository_api.json'
    manifest=json.loads(source.read_text());revision='5ced651d95a6190b885a4b1da562dbc014fd1a5a';repo='ksmehrab/op-hrg-qwen3vl4b-instruct'
    if manifest['sha']!=revision or manifest['id']!=repo:raise ValueError('Official checkpoint provenance differs')
    suffixes=('.safetensors','.json','.txt','.jinja')
    files=[f for f in manifest['siblings'] if '/' not in f['rfilename'] and f['rfilename'].endswith(suffixes)]
    if sum(f['rfilename'].endswith('.safetensors') for f in files)!=2:raise ValueError('Expected two complete official weight shards')
    assets={}
    for entry in files:
        p=CHECKPOINT/entry['rfilename']
        if p.stat().st_size!=entry['size']:raise ValueError('Official asset size differs '+p.name)
        digest=sha256(p)
        if entry.get('lfs'):
            if digest!=entry['lfs']['sha256']:raise ValueError('Official LFS SHA differs '+p.name)
        else:
            data=p.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=entry['blobId']:raise ValueError('Official Git blob differs '+p.name)
        assets[str(p.relative_to(ROOT))]=digest
    import transformers,subprocess
    package=Path(transformers.__file__).parent
    installed={str(p.relative_to(ROOT)):sha256(p) for folder in ['models/qwen3_vl'] for p in (package/folder).glob('*.py')}
    vendor=ROOT/'vendor/op-hrg_zenith';commit='eab9e30bb222a42e9a806177c1beb403a2e8b60c'
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=vendor,text=True).strip()!=commit:raise ValueError('Author source revision differs')
    author={}
    for name in ['training/prompts/ophrg_prompt.txt','evaluation/infer_pascalpart.py','evaluation/eval_base.py']:
        p=vendor/name
        if p.read_bytes()!=subprocess.check_output(['git','show',commit+':'+name],cwd=vendor):raise ValueError('Author source content differs '+name)
        author[name]=sha256(p)
    names=['scripts/evaluate_ophrg_rgbt.py','scripts/ophrg_rgbt_runtime.py','scripts/ophrg_rgbt_bootstrap.py','scripts/ophrg_rgbt_dependencies.py','scripts/custom_tasks/ophrg_rgbt_zenith.sh','scripts/ophrg_rgbt_parallel_bootstrap.py','scripts/custom_tasks/common.sh','scripts/evaluate_ophrg_zenith.py','scripts/evaluate_ophrg_thermal_zenith.py','scripts/rexseek_resume.py','scripts/verify_mllm_zero_shot.py','datasets/rgbt_grounding.py']
    return dict(version=2,model=repo,revision=revision,asset_sha256=assets,official_manifest_sha256=sha256(source),author_commit=commit,author_source_sha256=author,installed_model_source_sha256=installed,source_sha256={n:sha256(ROOT/n) for n in names},
        input_modality='RGB+T',fusion_operator='A+B',fusion='same frozen complete native Qwen3-VL main merger AND three DeepStack mergers raw A+B before original language image scatter/all three native residual injections; one original text/mrope/mask/cache stream',
        input_policy='original RGB / stored uint8 T channel0 repeat3; both original author1024x1024 PIL bilinear then unchanged native patch16 processor',
        expression_policy='current original whitespace collapse, lowercase, strip edge periods; complete author OP-HRG prompt',prompt=PROMPT,generation=dict(do_sample=False,max_new_tokens=2048,use_cache=True),seed='original torch.manual_seed1234 at load; greedy generation',
        precision='native BF16/FlashAttention2, no quantization or offload',selection='current original author final answer parser integer rounding; exactly one valid final box; auxiliary boxes ignored, multiple final boxes invalid; no union or GT choice',metrics='original integer-truncated xywh GT; FP32 continuous IoU>=.5/.7',
        datasets=args.datasets,splits=args.splits,limit=args.limit,annotations=annotations,data_root=str(args.data_root.resolve()),runtime_versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','transformers','Pillow','numpy','accelerate','safetensors','flash-attn']},execution_shards=args.num_shards,partition='original split index modulo execution_shards',single_process=args.num_shards==1,scope='project frozen RGB-T feature addition preserving current author-derived RGB/T box-only REC; not native author RGB-T')


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.merge.tmp')
    with temporary.open('w', encoding='utf8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def merge_split(output, ds, sp, expected, full_n, world):
    by_index = {}
    for rank in range(world):
        path = output/'.shards'/f'rank_{rank:02d}'/ds/f'{sp}_predictions.jsonl'
        rows = read_rows(path, repair_tail=False)
        subset = [meta for meta in expected if meta['index'] % world == rank]
        verify_rows(rows, subset, path)
        if len(rows) != len(subset):
            raise ValueError(f'Incomplete shard: {path}: {len(rows)}/{len(subset)}')
        for row in rows:
            if row['index'] in by_index:
                raise ValueError(f'Duplicate shard index: {ds}/{sp}/{row["index"]}')
            by_index[row['index']] = row
    if sorted(by_index) != [meta['index'] for meta in expected]:
        raise ValueError(f'Missing or extra merged sample indices: {ds}/{sp}')
    ordered = [by_index[meta['index']] for meta in expected]
    dest = output/ds/f'{sp}_predictions.jsonl'
    # A complete cached resume must not rewrite already verified canonical rows.
    if dest.exists():
        previous = read_rows(dest, repair_tail=False)
        verify_rows(previous, expected, dest)
        if previous != ordered:
            raise ValueError(f'Canonical result differs from shards: {dest}')
    else:
        write_rows(dest, ordered)
    return summary(ordered, full_n, len(expected))


def main():
    from datetime import timedelta
    import torch.distributed as dist
    p = argparse.ArgumentParser(description=__doc__)
    home = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1])))
    data = home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    p.add_argument('--data-root', type=Path, default=data/'image_data')
    p.add_argument('--split-root', type=Path, default=data/'ref_data_shuffled')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--limit', type=int)
    p.add_argument('--num-shards', type=int, default=8)
    p.add_argument('--log-interval', type=int, default=20)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args(); args.home = home
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if args.num_shards != world or not 0 <= rank < world:
        p.error('num-shards must equal torchrun WORLD_SIZE')
    if args.limit is not None and (args.limit <= 0 or args.output.name == 'full'):
        p.error('Positive diagnostic limit requires a separate output directory')
    if args.log_interval <= 0:
        p.error('log-interval must be positive')
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.splits)) != len(args.splits):
        p.error('Duplicate dataset/split')
    if any(args.output.resolve().is_relative_to((ROOT/'runs'/name).resolve()) for name in ['custom_official_rgb','custom_official_t']):
        p.error('Single-modal outputs protected')
    args.device = f'cuda:{local_rank}'
    torch.set_num_threads(4); torch.manual_seed(1234)
    if not args.check_only:
        torch.cuda.set_device(local_rank)
    if world > 1:
        # Only completion/metadata synchronization; each frozen model stays independent.
        dist.init_process_group('gloo', timeout=timedelta(hours=24))
    def barrier():
        if world > 1: dist.barrier()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0:
        lock = (args.output/'.evaluation.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    barrier()
    plans, annotations, paths, preflight = make_plans(args, check_headers=rank == 0)
    if rank == 0:
        print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} expressions, {len(paths)} paired images', flush=True)
        atomic_json(args.output/'paired_preflight.json', preflight)
    barrier()
    if args.check_only:
        if world > 1: dist.destroy_process_group()
        return
    spec = protocol(args, annotations) if rank == 0 else None
    if world > 1:
        payload = [spec]; dist.broadcast_object_list(payload, src=0); spec = payload[0]
    spec_path = args.output/'protocol.json'
    if rank == 0:
        if spec_path.exists():
            previous = json.loads(spec_path.read_text())
            if previous != spec:
                raise ValueError('Protocol mismatch: '+', '.join(k for k in set(previous)|set(spec) if previous.get(k) != spec.get(k)))
        else:
            if list(args.output.rglob('*_predictions.jsonl')):
                raise ValueError('Predictions without current parallel protocol; do not mix old single-card results')
            atomic_json(spec_path, spec)
    barrier()
    work = args.output/'.shards'/f'rank_{rank:02d}'
    work.mkdir(parents=True, exist_ok=True)
    shard_lock = (work/'.evaluation.lock').open('a')
    fcntl.flock(shard_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    predictor = None; metrics = {}
    for ds, sp, records, expected, full_n in plans:
        subset = [meta for meta in expected if meta['index'] % world == rank]
        path = work/ds/f'{sp}_predictions.jsonl'; path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=False); verify_rows(rows, subset, path)
        print(f'[GPU{rank}] {ds}/{sp}: resuming {len(rows)}/{len(subset)} (global index % {world} = {rank})', flush=True)
        if len(rows) < len(subset) and predictor is None:
            from ophrg_rgbt_runtime import Runtime
            predictor = Runtime(args.device)
            atomic_json(work/'runtime.json', dict(python=sys.executable, torch=torch.__version__, device=args.device,
                parameters=sum(p.numel() for p in predictor.model.parameters()),
                trainable_parameters=sum(p.numel() for p in predictor.model.parameters() if p.requires_grad),
                loading=predictor.loading, attention='native checkpoint BF16 FlashAttention2', actual_gpu_count=world))
        started = time.perf_counter()
        with path.open('a', encoding='utf8') as stream:
            for meta in subset[len(rows):]:
                rgb_path, t_path = paths[meta['filename']]
                with Image.open(rgb_path) as im:
                    rgb = np.asarray(im.convert('RGB')); w, h = im.size
                thermal, mode = read_thermal(t_path)
                torch.cuda.synchronize(args.device); t0 = time.perf_counter()
                result = predictor(rgb_path, thermal, meta['caption'])
                torch.cuda.synchronize(args.device); elapsed = time.perf_counter()-t0
                pred = result['pred_xyxy']
                iou = float(box_iou_float32(pred, meta['gt_xyxy'])) if pred is not None else 0.
                if (result['width'], result['height']) != (w, h):
                    raise ValueError('Native output dimensions differ')
                row = dict(**(meta | result), iou=iou, thermal_mode=mode,
                    rgb_pixels_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),
                    predictor_seconds=elapsed, fusion='A+B')
                verify_rows([row], [meta], path); append_row(stream, row); rows.append(row)
                if len(rows) == 1:
                    atomic_json(work/'first_fusion_audit.json', predictor.last_fusion_audit)
                if len(rows) == 1 or len(rows) % args.log_interval == 0 or len(rows) == len(subset):
                    m = summary(rows, full_n, len(subset))
                    print(f'[GPU{rank}] {ds}/{sp} {len(rows)}/{len(subset)} global_index={meta["index"]} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        barrier()
        if rank == 0:
            metrics.setdefault(ds, {})[sp] = merge_split(args.output, ds, sp, expected, full_n, world)
            atomic_json(args.output/'metrics.json', metrics)
        barrier()
    if rank == 0:
        atomic_json(args.output/'complete.json', dict(selected_complete=True,
            complete=all(v['complete'] for splits in metrics.values() for v in splits.values()),
            records=sum(v['n'] for splits in metrics.values() for v in splits.values()),
            actual_gpu_count=world, single_process=world==1, protocol_sha256=sha256(spec_path)))
        print('OP-HRG RGB-T selected splits merged and verified', flush=True)
    barrier()
    if world > 1: dist.destroy_process_group()


if __name__ == '__main__':
    main()
