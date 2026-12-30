#!/usr/bin/env python3
"""Official WeDetect-Base-Uni + WeDetect-Ref-4B thermal-only zero-shot evaluation, resumable."""
import argparse
import hashlib
import fcntl
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from datasets.rgbt_grounding import split_path
from wedetect_protocol import build_prompt, validate_selection
from wedetect_thermal_pixels import resolve_image, thermal_png
from rexseek_resume import read_rows, append_row, atomic_json
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS = ('train','val','test','testA','testB','testC')
REVISION = '990e6a9320e0a04f08c6c1e9760c3f0e8f6ba9ef'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):
            h.update(chunk)
    return h.hexdigest()


def gt_box(record):
    x,y,w,h = map(int,record[2])
    return [x,y,x+w,y+h]


def saved_stats(path,records,partial=False):
    rows = read_rows(path,repair_tail=partial)
    if len(rows) > len(records):
        raise ValueError(f'Too many saved samples: {path}')
    c50 = c70 = invalid = 0
    total_iou = 0.
    for i,row in enumerate(rows):
        record = records[i]
        identity = dict(index=i,filename=record[0],caption=str(record[3]),
                        input_phrase=str(record[3]),gt_xyxy=gt_box(record))
        if any(row.get(k) != v for k,v in identity.items()):
            raise ValueError(f'Annotation identity mismatch: {path}:{i}')
        parsed = validate_selection(row)
        if any(row.get(k) != v for k,v in parsed.items()):
            raise ValueError(f'Saved response parsing mismatch: {path}:{i}')
        pred = parsed['pred_xyxy']
        iou = box_iou_float32(pred,identity['gt_xyxy']) if pred is not None else 0.
        if abs(iou-row['iou']) > 1e-5:
            raise ValueError(f'Saved IoU mismatch: {path}:{i}')
        c50 += int(iou >= .5); c70 += int(iou >= .7)
        invalid += int(pred is None); total_iou += iou
    return len(rows),c50,c70,invalid,total_iou


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/wedetect-ref-4b')
    p.add_argument('--data-root',type=Path,default=DATA/'image_data')
    p.add_argument('--split-root',type=Path,default=DATA/'ref_data_shuffled')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--device',choices=('cuda','cuda:0'),default='cuda:0')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--check-only',action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    a.output = a.output.resolve()
    # Acquire before any partial-tail repairs or output mutation. Keep descriptor alive.
    output_lock = None
    if not a.check_only:
        a.output.mkdir(parents=True, exist_ok=True)
        output_lock = (a.output/'.evaluation.lock').open('a')
        try:
            fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Output already in use: {a.output}')
    integrity = json.loads((a.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'fushh7/WeDetect-Ref-4B' or integrity.get('revision') != REVISION:
        raise ValueError('Unexpected official WeDetect-Ref checkpoint revision')
    shards = set(json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shards.issubset(integrity['sha256']):
        raise ValueError('Checkpoint verification incomplete')
    for name, expected in integrity['sha256'].items():
        if sha256(a.checkpoint/name) != expected:
            raise ValueError(f'Official Ref checkpoint digest mismatch: {name}')
    print('Official Ref checkpoint: all shard and tokenizer SHA256 checks passed', flush=True)
    proposer_path=ROOT/'checkpoints/wedetect-base-uni/wedetect_base_uni.pth'
    proposer_sha='e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82'
    if sha256(proposer_path)!=proposer_sha:
        raise ValueError('Official WeDetect-Base-Uni digest mismatch')
    code_files=['scripts/evaluate_wedetect_thermal.py','scripts/wedetect_thermal_pixels.py','scripts/wedetect_protocol.py',
        'scripts/wedetect_runtime.py','scripts/rexseek_resume.py',
        'vendor/WeDetect/generate_proposal.py','vendor/WeDetect/infer_wedetect_ref.py','vendor/WeDetect/vis.py',
        'vendor/WeDetect/wedetect_ref/models/qwen3vl_referring.py',
        'vendor/WeDetect/wedetect_ref/models/vision_process.py']
    settings=dict(method='WeDetect-Base-Uni + WeDetect-Ref-4B',checkpoint_integrity=integrity,
        official_code_revision='42c34c6742a22f26280bb0e59f95a701baee1a32',
        proposer_sha256=proposer_sha,
        source_sha256={name:sha256(ROOT/name) for name in code_files},
        checkpoint_assets_sha256={path.name:sha256(path) for path in a.checkpoint.iterdir()
            if path.suffix in ('.json','.jinja','.txt') and path.is_file()},
        runtime_versions={n:importlib.metadata.version(n) for n in
            ('torch','torchvision','transformers','timm','accelerate')},
        rgb_only=False,input_modality='thermal',target_dataset_training=False,record_limit=a.limit,
        thermal_conversion='stored uint8 first channel repeated three times; original dimensions; lossless PNG; identical pixels to BOTH Base-Uni proposer and Ref',
        data_root=str(a.data_root.resolve()),split_root=str(a.split_root.resolve()),
        prompt=build_prompt('{expression}'),
        preprocessing='official Ref process_vision_info image_patch_size16, 900-1600 tokens; native processor do_resize=False; proposer 640x640 letterbox RGB /255',
        proposals=dict(network='official WeDetect-Base-Uni',num_prompts=256,num_proposals=100,
            cache='per converted thermal image, independent of text; isolated from RGB'),
        precision='official BF16 Ref and proposal coordinates; FP32 proposer; FlashAttention2',
        inference='one native forward classifier, sigmoid then CUDA torch.topk(k=1); no generation or threshold',
        metric='float32 IoU >=0.5/0.7; invalid/empty predictions count as failure; runtime errors abort')
    protocol_file = a.output/'protocol.json'
    old = json.loads(protocol_file.read_text()) if protocol_file.exists() else {}
    nonempty = a.output.exists() and any(p.name != '.evaluation.lock' for p in a.output.iterdir())
    if nonempty and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    if nonempty:
        for k,v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Incompatible resume protocol: {k}')
    plans = []
    annotations = old.get('annotations',{})
    for dataset in a.datasets:
        for split in a.splits:
            ann = split_path(a.split_root,dataset,split)
            digest = sha256(ann)
            previous = annotations.get(dataset,{}).get(split)
            if previous is not None and previous != digest:
                raise ValueError(f'Annotation changed: {ann}')
            records = torch.load(ann,map_location='cpu',weights_only=False)
            full_n = len(records)
            if a.limit is not None:
                records = records[:a.limit]
            for record in records:
                if not str(record[3]).strip():
                    raise ValueError(f'Invalid expression: {record[0]}')
                resolve_image(a.data_root, record[0])
            final = a.output/dataset/f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both final and partial exist: {final}')
            stats = saved_stats(final if final.exists() else partial,records,not final.exists())
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final predictions: {final}')
            plans.append((dataset,split,records,full_n,final,partial,stats))
            annotations.setdefault(dataset,{})[split] = digest
    print(f'Preflight passed: {len(plans)} splits, {sum(len(v[2]) for v in plans)} records',flush=True)
    if a.check_only:
        return
    a.output.mkdir(parents=True,exist_ok=True)
    atomic_json(protocol_file,dict(**settings,annotations=annotations,datasets=a.datasets,splits=a.splits))
    metrics_file = a.output/'metrics.json'
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    runtime = None
    for dataset,split,records,full_n,final,partial,stats in plans:
        n,c50,c70,invalid,total_iou = stats
        resumed = n
        started = time.perf_counter()
        if not final.exists():
            if runtime is None:
                from wedetect_runtime import WeDetectRuntime
                import random,numpy as np
                random.seed(20); np.random.seed(20); torch.manual_seed(20); torch.cuda.manual_seed_all(20)
                runtime = WeDetectRuntime(a.checkpoint,a.output,a.device)
                started = time.perf_counter()
            partial.parent.mkdir(parents=True,exist_ok=True)
            with partial.open('a',encoding='utf-8') as stream:
                for index in range(n,len(records)):
                    record = records[index]
                    path, thermal_hash = thermal_png(resolve_image(a.data_root, record[0]))
                    with Image.open(path) as source:
                        image = source.convert('RGB')
                    result = runtime(image,record[0],str(record[3]),path)
                    parsed = validate_selection(result)
                    gt,pred = gt_box(record),parsed['pred_xyxy']
                    iou = box_iou_float32(pred,gt) if pred is not None else 0.
                    append_row(stream,dict(index=index,filename=record[0],caption=str(record[3]),
                        input_phrase=str(record[3]),width=image.width,height=image.height,
                        gt_xyxy=gt,iou=iou,thermal_pixel_sha256=thermal_hash,**result,**parsed))
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                    invalid += int(pred is None); total_iou += iou
                    if n%20 == 0 or n == len(records):
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s',flush=True)
            partial.replace(final)
        prior = metrics.get(dataset,{}).get(split,{})
        metrics.setdefault(dataset,{})[split] = dict(n=n,full_split_n=full_n,complete=(n==full_n),
            correct50=c50,correct70=c70,invalid=invalid,acc50=c50/max(n,1),acc70=c70/max(n,1),
            mean_iou=total_iou/max(n,1),seconds=prior.get('seconds',0)+time.perf_counter()-started,
            resumed_records=resumed,seconds_excludes_prior_partial=bool(resumed and not prior),
            annotation_sha256=annotations[dataset][split],prediction_file=str(final))
        atomic_json(metrics_file,metrics)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__ == '__main__':
    main()
