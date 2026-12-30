#!/usr/bin/env python3
"""UPN-Large + ChatRex-7B thermal-only zero-shot evaluation, resumable."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import fcntl
from collections import Counter
import numpy as np
from pathlib import Path
import sys
import time

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from datasets.rgbt_grounding import split_path
from chatrex_protocol import build_prompt, parse_response
from rexseek_resume import read_rows, append_row, atomic_json
from verify_mllm_zero_shot import box_iou_float32

DATA_HOME = Path(os.environ.get('CHATREX_DATA_HOME', str(ROOT.parents[1])))
DATA = DATA_HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS = ('train','val','test','testA','testB','testC')
REVISION = '55e8fe852bea416045aabecb35de24ab81cf6ffa'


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
                        input_phrase=str(record[3]),gt_xyxy=gt_box(record),
                        input_modality='T',thermal_representation='first_channel_repeat3_uint8')
        if any(row.get(k) != v for k,v in identity.items()):
            raise ValueError(f'Annotation identity mismatch: {path}:{i}')
        parsed = parse_response(row['response'],row['candidate_boxes'])
        if any(row.get(k) != v for k,v in parsed.items()):
            raise ValueError(f'Saved response parsing mismatch: {path}:{i}')
        pred = parsed['pred_xyxy']
        iou = box_iou_float32(pred,identity['gt_xyxy']) if pred is not None else 0.
        if abs(iou-row['iou']) > 1e-5:
            raise ValueError(f'Saved IoU mismatch: {path}:{i}')
        c50 += int(iou >= .5); c70 += int(iou >= .7)
        invalid += int(pred is None); total_iou += iou
    return len(rows),c50,c70,invalid,total_iou


def resolve_image(path):
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            relocated = DATA_HOME/target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def thermal_triplicate(path):
    with Image.open(path) as source:
        mode = source.mode
        if mode not in ('L', 'RGB', 'RGBA'):
            raise ValueError(f'Unsupported stored thermal mode {mode}: {path}')
        pixels = np.asarray(source)
    channel = pixels[..., 0] if pixels.ndim == 3 else pixels
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError(f'Expected uint8 thermal first channel: {path}; no implicit bit-depth conversion')
    return np.ascontiguousarray(np.repeat(channel[..., None], 3, axis=2)), mode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/chatrex-7b')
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
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        p.error('Thermal evaluation cannot write into historical RGB results')
    a.output.mkdir(parents=True,exist_ok=True)
    lock = (a.output/'.evaluation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    integrity = json.loads((a.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'IDEA-Research/ChatRex-7B' or integrity.get('revision') != REVISION:
        raise ValueError('Unexpected official ChatRex checkpoint revision')
    shards = set(json.loads((a.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if any(not (a.checkpoint/name).is_file() for name in shards):
        raise FileNotFoundError('Missing pinned ChatRex checkpoint shard')
    if not shards.issubset(integrity['sha256']):
        raise ValueError('Checkpoint verification incomplete')
    upn = json.loads((ROOT/'checkpoints/upn-large/provenance.json').read_text())
    if sha256(ROOT/'checkpoints/upn-large/upn_large.pth') != upn['sha256']:
        raise ValueError('UPN local checkpoint digest changed')
    code_files = ['scripts/evaluate_chatrex_thermal.py','scripts/chatrex_thermal_bootstrap.py','scripts/chatrex_protocol.py',
        'scripts/chatrex_runtime.py','scripts/rexseek_resume.py',
        'vendor/ChatRex/tests/test_chatrex_detection.py',
        'vendor/ChatRex/chatrex/upn/inference_wrapper.py',
        'vendor/ChatRex/chatrex/upn/configs/upn_large.py',
        'vendor/ChatRex/chatrex/upn/ops/src/cuda/ms_deform_attn_cuda.cu',
        'vendor/ChatRex/chatrex/tools/visualize.py']
    settings = dict(method='UPN-Large + ChatRex-7B',checkpoint_integrity=integrity,
        official_code_revision='89925a39b2b240047f1633f52da99c6bdb2957ce',upn_provenance=upn,
        source_sha256={name:sha256(ROOT/name) for name in code_files},
        checkpoint_assets_sha256={path.name:sha256(path) for path in a.checkpoint.iterdir()
                                 if path.suffix in ('.json','.py','.model') and path.is_file()},
        runtime_versions={n:importlib.metadata.version(n) for n in
            ('torch','torchvision','transformers','timm','mmengine','open-clip-torch')},
        rgb_only=False,input_modality='T',thermal_representation='first_channel_repeat3_uint8',
        image_policy='original uint8 thermal first channel repeated3; no external resize, equalization, pseudocolor or normalization',
        target_dataset_training=False,record_limit=a.limit,
        prompt=build_prompt('{expression}'),
        preprocessing='official processor.process: center square padding, 768x768 auxiliary ConvNeXt + interpolated 336x336 CLIP; UPN short side 800 long side <=1333 ImageNet normalization',
        proposals=dict(network='original UPN-Large',prompt_type='fine_grained_prompt',min_score=.3,nms_value=.8,
            cache='isolated thermal output only; per IR image, text independent; all filtered candidates, original ordering'),
        precision='official default FP32 model weights; ChatRex BF16 autocast; UPN FP32; no quantization',
        generation=dict(max_new_tokens=512,do_sample=False,eos_and_pad='official processor tokenizer',seed=20),
        parsing='first literal object index in complete objects regions, invalid first selection is a miss',
        metric='float32 IoU >=0.5/0.7; invalid output or empty proposals counts as failure; runtime errors abort')
    protocol_file = a.output/'protocol.json'
    old = json.loads(protocol_file.read_text()) if protocol_file.exists() else {}
    nonempty = any(path.name not in ('.evaluation.lock','thermal_preflight.json') for path in a.output.iterdir())
    if nonempty and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    if nonempty:
        for k,v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Incompatible resume protocol: {k}')
    plans, image_paths = [], {}
    image_root = a.data_root/'rgbtvg/rgbtvg-images/all'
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
                    raise ValueError(f'Empty expression: {record[0]}')
                filename = str(record[0])
                if filename not in image_paths:
                    image_paths[filename] = (resolve_image(image_root/'ir'/filename),resolve_image(image_root/'rgb'/filename))
            final = a.output/dataset/f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both final and partial exist: {final}')
            stats = saved_stats(final if final.exists() else partial,records,not final.exists())
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final predictions: {final}')
            plans.append((dataset,split,records,full_n,final,partial,stats))
            annotations.setdefault(dataset,{})[split] = digest
    modes, dimensions = Counter(), Counter()
    for filename, (thermal_path, rgb_path) in image_paths.items():
        with Image.open(thermal_path) as image:
            mode, size = image.mode, image.size
            if mode not in ('L','RGB','RGBA'):
                raise ValueError(f'Unsupported stored thermal mode {mode}: {thermal_path}')
        # RGB pixels never enter the model; only paired geometry is checked.
        with Image.open(rgb_path) as image:
            if image.size != size:
                raise ValueError(f'Unaligned thermal/RGB dimensions for {filename}: {size} vs {image.size}')
        modes[mode] += 1; dimensions[str(size)] += 1
    audit = dict(input_modality='T',representation='first_channel_repeat3_uint8',
        splits=len(plans),records=sum(len(v[2]) for v in plans),unique_images=len(image_paths),
        thermal_storage_modes=dict(modes),dimensions=dict(dimensions),paired_dimensions_verified=True)
    atomic_json(a.output/'thermal_preflight.json',audit)
    print(f'Preflight passed: {len(plans)} splits, {audit["records"]} records, {len(image_paths)} unique thermal images; modes={dict(modes)}',flush=True)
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
                from chatrex_runtime import ChatRexRuntime
                import random,numpy as np
                random.seed(20); np.random.seed(20); torch.manual_seed(20); torch.cuda.manual_seed_all(20)
                runtime = ChatRexRuntime(a.checkpoint,a.output,a.device)
                atomic_json(a.output/'thermal_runtime.json',dict(python=sys.executable,torch=torch.__version__,device=a.device,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(a.device),input_modality='T',batch_size=1))
                started = time.perf_counter()
            partial.parent.mkdir(parents=True,exist_ok=True)
            with partial.open('a',encoding='utf-8') as stream:
                for index in range(n,len(records)):
                    record = records[index]
                    path, _ = image_paths[str(record[0])]
                    array, mode = thermal_triplicate(path)
                    image = Image.fromarray(array,mode='RGB')
                    torch.cuda.synchronize(a.device)
                    inference_started = time.perf_counter()
                    result = runtime(image,record[0],str(record[3]),path)
                    torch.cuda.synchronize(a.device)
                    inference_seconds = time.perf_counter()-inference_started
                    parsed = parse_response(result['response'],result['candidate_boxes'])
                    gt,pred = gt_box(record),parsed['pred_xyxy']
                    iou = box_iou_float32(pred,gt) if pred is not None else 0.
                    append_row(stream,dict(index=index,filename=record[0],caption=str(record[3]),
                        input_phrase=str(record[3]),width=image.width,height=image.height,
                        gt_xyxy=gt,iou=iou,input_modality='T',thermal_representation='first_channel_repeat3_uint8',
                        thermal_storage_mode=mode,thermal_pixels_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                        inference_seconds=inference_seconds,**result,**parsed))
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                    invalid += int(pred is None); total_iou += iou
                    if n%20 == 0 or n == len(records):
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s',flush=True)
            partial.replace(final)
        prior = metrics.get(dataset,{}).get(split,{})
        metrics.setdefault(dataset,{})[split] = dict(n=n,full_split_n=full_n,
            correct50=c50,correct70=c70,invalid=invalid,acc50=c50/max(n,1),acc70=c70/max(n,1),
            mean_iou=total_iou/max(n,1),seconds=prior.get('seconds',0)+time.perf_counter()-started,
            resumed_records=resumed,seconds_excludes_prior_partial=bool(resumed and not prior),
            annotation_sha256=annotations[dataset][split],prediction_file=str(final))
        atomic_json(metrics_file,metrics)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__ == '__main__':
    main()
