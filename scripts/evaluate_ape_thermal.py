#!/usr/bin/env python3
"""APE-L_D T-only zero-shot grounding: original thermal first channel repeated 3x."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
CONFIG = ROOT/'vendor/APE/configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k.py'
WEIGHT_SHA256 = '3548f41a3238148180e08fd4b16c71f4abc3ac3caf9c8434444462d1bdb7f965'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_image(path, data_home):
    """Read original images; handle copied old-prefix symlinks without mutating them."""
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            relocated = data_home/target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def thermal_triplicate(path):
    with Image.open(path) as image:
        mode = image.mode
        thermal = np.asarray(image)
    if thermal.ndim == 3:
        thermal = thermal[..., 0]  # Same thermal-channel convention as the dataset.
    if thermal.ndim != 2 or thermal.dtype != np.uint8:
        raise ValueError(f'Expected provided uint8 thermal image, got {mode}/{thermal.dtype}/{thermal.shape}: {path}; no implicit windowing or bit-depth conversion')
    repeated = np.repeat(thermal[..., None], 3, axis=2)
    assert np.array_equal(repeated[..., 0], repeated[..., 1])
    assert np.array_equal(repeated[..., 0], repeated[..., 2])
    return np.ascontiguousarray(repeated), mode


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x+w, y+h]


def summary(rows, total):
    n = len(rows)
    counts = {name: sum(row['iou'] >= threshold for row in rows) for name, threshold in [('correct50', .5), ('correct70', .7)]}
    return dict(n=n, full_split_n=total, complete=n == total, **counts,
                acc50=counts['correct50']/max(n,1), acc70=counts['correct70']/max(n,1),
                invalid=sum(row['pred_xyxy'] is None for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path(os.environ.get('APE_DATA_HOME', str(ROOT.parents[1])))
    data = home/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
    parser.add_argument('--model', type=Path, default=ROOT/'checkpoints/ape/ape_l_d_model_final.pth')
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--data-root', type=Path, default=data/'image_data')
    parser.add_argument('--split-root', type=Path, default=data/'ref_data_shuffled')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--log-interval', type=int, default=20)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.log_interval <= 0:
        parser.error('--log-interval must be positive')
    if args.output.resolve().is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        parser.error('Thermal evaluation must not write inside historical RGB outputs')
    for path in [args.model, args.config]:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print('APE-L_D: modality=T; uint8 first thermal channel repeated three times; batch=1', flush=True)
    model_sha = sha256(args.model)
    if model_sha != WEIGHT_SHA256:
        raise ValueError('APE checkpoint SHA256 differs from the verified RGB baseline')
    image_root = args.data_root/'rgbtvg/rgbtvg-images/all'
    plans, annotations, image_paths = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            expected = []
            for i, rec in enumerate(records):
                filename = str(rec[0])
                path = resolve_image(image_root/'ir'/filename, home)
                rgb_path = resolve_image(image_root/'rgb'/filename, home)
                image_paths.setdefault(filename, (path, rgb_path))
                expected.append(dict(index=i, filename=filename, caption=str(rec[3]).replace('\n',' ').strip(), gt_xyxy=gt_box(rec), input_modality='T'))
            annotations[f'{dataset}/{split}'] = sha256(annotation)
            plans.append((dataset, split, records, expected, full_n))
    modes, dimensions = Counter(), Counter()
    for filename, (path, rgb_path) in image_paths.items():
        # Read headers for all unique paired images. RGB pixel data never goes to APE.
        with Image.open(path) as image:
            mode, size = image.mode, image.size
            if mode not in ('L','RGB','RGBA'):
                raise ValueError(f'Unsupported thermal representation {mode}: {path}')
        with Image.open(rgb_path) as rgb:
            if rgb.size != size:
                raise ValueError(f'Unaligned thermal/RGB dimensions for {filename}: {size} vs {rgb.size}')
        modes[mode] += 1; dimensions[str(size)] += 1
    print(f'Preflight passed: {len(plans)} splits, {sum(len(plan[2]) for plan in plans)} records, {len(image_paths)} unique thermal images; modes={dict(modes)}', flush=True)
    audit = dict(modality='T', thermal_storage_modes=dict(modes), dimensions=dict(dimensions), unique_images=len(image_paths), paired_dimensions_verified=True,
                 representation='first stored thermal channel repeated 3x; uint8; no equalization, pseudocolor, external resize, per-image normalization or thermal training')
    atomic_json(args.output/'thermal_preflight.json', audit)
    if args.check_only:
        return
    manifest = dict(method='APE-L_D T-only zero-shot transfer', input_modality='T',
        thermal_representation=audit['representation'], model_sha256=model_sha,
        config_sha256=sha256(args.config), evaluator_sha256=sha256(Path(__file__)), bootstrap_sha256=sha256(ROOT/'scripts/ape_thermal_bootstrap.py'),
        historical_rgb_protocol_sha256=sha256(ROOT/'runs/custom_official_rgb/ape/full/protocol.json'),
        preprocessing='unchanged RGB baseline APE LazyConfig and DefaultPredictor; original thermal size; official aspect-ratio resize max1024 and model normalization',
        model_overrides=dict(language_cache_dir=None, language_dtype='float32', score_threshold=0.0),
        prediction='highest-score official returned instance; no GT selection',
        text='same as RGB baseline: original expression with newline-to-space and strip',
        datasets=args.datasets, splits=args.splits, limit=args.limit, annotation_sha256=annotations,
        metrics='float32 continuous xyxy IoU >=0.5 and >=0.7; invalid predictions count as misses')
    protocol = args.output/'protocol.json'
    if protocol.exists():
        previous = json.loads(protocol.read_text())
        if previous != manifest:
            raise ValueError('Protocol mismatch: '+', '.join(k for k in set(previous)|set(manifest) if previous.get(k)!=manifest.get(k)))
    else:
        atomic_json(protocol, manifest)
    predictor = None
    metrics = {}
    for dataset, split, records, expected, full_n in plans:
        path = args.output/dataset/f'{split}_predictions.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True)
        validate_prefix(rows, expected, ('index','filename','caption','gt_xyxy','input_modality'), path)
        for row in rows:
            iou = box_iou_float32(row['pred_xyxy'],row['gt_xyxy']) if row['pred_xyxy'] else 0.0
            if abs(iou-row['iou']) > 1e-6:
                raise ValueError(f'Resume IoU mismatch: {path}:{row["index"]}')
        print(f'{dataset}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
        if len(rows)<len(records) and predictor is None:
            from detectron2.config import LazyConfig
            from ape.engine.defaults import DefaultPredictor
            cfg = LazyConfig.load(str(args.config))
            cfg.train.init_checkpoint = str(args.model.resolve())
            cfg.train.device = args.device
            if 'model_language' in cfg.model:
                cfg.model.model_language.cache_dir = None
                cfg.model.model_language.dtype = 'float32'
            cfg.model.model_vision.test_score_thresh = 0.0
            predictor = DefaultPredictor(cfg)
            atomic_json(args.output/'runtime.json',dict(python=sys.executable,torch=torch.__version__,device=args.device,visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),input_modality='T',batch_size=1))
        c50=sum(row['iou']>=.5 for row in rows);c70=sum(row['iou']>=.7 for row in rows);invalid=sum(row['pred_xyxy'] is None for row in rows)
        started = time.perf_counter()
        with path.open('a',encoding='utf8') as stream:
            for i in range(len(rows),len(records)):
                rec=records[i];thermal_path,_=image_paths[str(rec[0])]
                image, mode = thermal_triplicate(thermal_path)
                h,w=image.shape[:2]
                if str(args.device).startswith('cuda'):
                    torch.cuda.synchronize(args.device)
                t0=time.perf_counter()
                with torch.inference_mode():
                    result=predictor(image,expected[i]['caption'])
                if str(args.device).startswith('cuda'):
                    torch.cuda.synchronize(args.device)
                seconds=time.perf_counter()-t0
                instances=result.get('instances');pred=score=None;error=None
                if instances is not None and len(instances)>0:
                    best=int(instances.scores.argmax())
                    pred=[float(x) for x in instances.pred_boxes.tensor[best].cpu()]
                    score=float(instances.scores[best].cpu())
                    if not all(math.isfinite(x) for x in pred) or pred[2]<=pred[0] or pred[3]<=pred[1]:
                        pred=None;error='nonfinite_or_degenerate_box'
                else:
                    error='no_returned_instances'
                iou=box_iou_float32(pred,expected[i]['gt_xyxy']) if pred else 0.0
                row=dict(expected[i],pred_xyxy=pred,score=score,iou=iou,parse_error=error,width=w,height=h,thermal_mode=mode,
                         repeated_channels_identical=True,predictor_seconds=seconds)
                append_row(stream,row);rows.append(row)
                c50+=iou>=.5;c70+=iou>=.7;invalid+=pred is None
                if i==0 or (i+1)%args.log_interval==0 or i+1==len(records):
                    print(f'{dataset}/{split} {i+1}/{len(records)} Acc50={100*c50/(i+1):.2f} Acc70={100*c70/(i+1):.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s',flush=True)
        metrics.setdefault(dataset,{})[split]=summary(rows,full_n)
        atomic_json(args.output/'metrics.json',metrics)
    print(f'Completed T-only: {args.output}',flush=True)

if __name__=='__main__':
    main()
