#!/usr/bin/env python3
"""Hi-Token RGB-only zero-shot evaluation following the official model-card inference."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from rexseek_resume import read_rows

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from PIL import Image
from hitoken_protocol import build_prompt, parse_response
from verify_mllm_zero_shot import box_iou_float32

HOME=ROOT.parents[1]
DATA=HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = '846569732bc6ef45f5c0c376079c6dc676331579'


def thermal_path(root,name):
    p=root/'rgbtvg/rgbtvg-images/all/ir'/name
    if p.is_file():return p
    if p.is_symlink():
        t=os.readlink(p)
        if t.startswith('../../'):
            q=HOME/t[len('../../'):]
            if q.is_file():return q
    raise FileNotFoundError(p)
def thermal_pixels(path):
    with Image.open(path) as im:mode=im.mode;a=np.asarray(im)
    if mode not in ('L','RGB','RGBA'):raise ValueError(mode)
    if a.ndim==3:a=a[...,0]
    if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('Expected stored uint8 thermal channel')
    return np.ascontiguousarray(np.repeat(a[...,None],3,axis=2)),mode


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, obj):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def inspect_saved(path, records):
    if path.exists():
        for row in read_rows(path,repair_tail=True):
            if row.get('modality')!='T':raise ValueError('Non-thermal cache')
    n = c50 = c70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(records):
                    raise ValueError(f'Too many records: {path}')
                rec = records[n]
                expected = dict(index=n, filename=rec[0], caption=str(rec[3]),
                                input_phrase=str(rec[3]), gt_xyxy=gt_box(rec))
                if any(row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f'Annotation identity mismatch: {path}:{n}')
                pred = row['pred_xyxy']
                decoded = parse_response(row['response'], row['width'], row['height'])
                if pred != decoded['pred_xyxy'] or row['coordinate_indices'] != decoded['coordinate_indices']:
                    raise ValueError(f'Coordinate mapping mismatch: {path}:{n}')
                iou = box_iou_float32(pred, row['gt_xyxy']) if pred is not None else 0.0
                invalid += int(pred is None)
                if abs(iou-row['iou']) > 1e-5:
                    raise ValueError(f'IoU mismatch: {path}:{n}')
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                iou_sum += iou
    return n, c50, c70, invalid, iou_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/hi-token')
    parser.add_argument('--data-root', type=Path, default=DATA/'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):parser.error('RGB output protected')
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    protocol_path = args.output/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'xyzzzh/Hi-Token' or integrity.get('revision') != MODEL_REVISION:
        raise ValueError('Unexpected checkpoint repository/revision')
    expected = set(json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(integrity['sha256']):
        raise ValueError('Incomplete checkpoint SHA256 verification')
    settings = dict(model='xyzzzh/Hi-Token', checkpoint_integrity=integrity,
        official_model_card_revision=MODEL_REVISION,
        model_card_sha256=sha256(args.checkpoint/'README.md'),
        parser_sha256=sha256(ROOT/'scripts/hitoken_protocol.py'),
        processor_configuration_sha256={name:sha256(args.checkpoint/name) for name in
            ('config.json','preprocessor_config.json','tokenizer_config.json','added_tokens.json',
             'generation_config.json','chat_template.jinja')},
        rgb_only=False, modality="T", evaluator_sha256=sha256(__file__), target_dataset_training=False, record_limit=args.limit,
        preprocessing='official AutoProcessor from checkpoint; original uint8 thermal channel repeated3; native dynamic size; no resize override',
        precision='official torch_dtype=auto (BF16 checkpoint); no quantization',
        prompt='Please provide the bounding box coordinate of the region this sentence describes: {expression}.',
        generation=dict(max_new_tokens=128, do_sample=False, use_cache=True),
        parsing='retain special tokens; 12 axis/place-value tokens; indices/999 * original width,height; no GT selection',
        metric='float32 IoU >= 0.5/0.7; invalid/degenerate boxes are misses; inference errors abort')
    if nonempty:
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Incompatible resume protocol: {k}')
    plans = []
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            ann_hash = sha256(ann)
            previous = old.get('annotations', {}).get(dataset, {}).get(split)
            if previous and previous != ann_hash:
                raise ValueError(f'Annotation changed: {ann}')
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for rec in records:
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
                thermal_path(args.data_root,rec[0])
            final = args.output/dataset/f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both partial and final files exist: {final}')
            stats = inspect_saved(final if final.exists() else partial, records)
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final file: {final}')
            plans.append(dict(dataset=dataset, split=split, records=records, full_n=full_n,
                              ann_hash=ann_hash, final=final, partial=partial, stats=stats))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p["records"]) for p in plans)} records', flush=True)
    if args.check_only:
        return
    for name,expected_sha in integrity['sha256'].items():
        if sha256(args.checkpoint/name)!=expected_sha:raise ValueError('Checkpoint SHA mismatch: '+name)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(**settings, datasets=args.datasets, splits=args.splits,
        annotations=old.get('annotations', {}),
        versions={n:importlib.metadata.version(n) for n in
                  ('torch', 'torchvision', 'transformers', 'Pillow', 'huggingface-hub')})
    for p in plans:
        protocol['annotations'].setdefault(p['dataset'], {})[p['split']] = p['ann_hash']
    atomic_json(protocol_path, protocol)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = processor = None
    for p in plans:
        dataset, split, records = p['dataset'], p['split'], p['records']
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            if model is None:
                processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    args.checkpoint, torch_dtype='auto', device_map=args.device,
                    local_files_only=True).eval()
                tokens = [f'<{axis}_{place}_{digit}>' for axis in ('x','y')
                          for place in ('hundreds','tens','ones') for digit in range(10)]
                ids = [processor.tokenizer.encode(token, add_special_tokens=False) for token in tokens]
                if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != 60:
                    raise ValueError('The 60 coordinate tokens were not loaded as distinct single tokens')
                size = processor.image_processor.size
                atomic_json(args.output/'model_runtime.json', dict(
                    parameter_count=sum(v.numel() for v in model.parameters()),
                    weight_dtype=str(next(model.parameters()).dtype),
                    attention=model.config._attn_implementation,
                    processor_class=type(processor.image_processor).__name__, processor_size=dict(size)))
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image=thermal_path(args.data_root,rec[0])
                    pixels,storage_mode=thermal_pixels(image)
                    pixel_sha=hashlib.sha256(pixels.tobytes()).hexdigest()
                    rgb=Image.fromarray(pixels)
                    width, height = rgb.size
                    messages = [dict(role='user', content=[dict(type='image'),
                        dict(type='text', text=build_prompt(str(rec[3])))])]
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[prompt], images=[rgb], padding=True, return_tensors='pt').to(model.device)
                    if not (args.output/'first_input_geometry.json').exists():
                        atomic_json(args.output/'first_input_geometry.json', dict(
                            original_size=[width,height], image_grid_thw=inputs['image_grid_thw'].cpu().tolist(),
                            patch_size=processor.image_processor.patch_size,
                            input_ids_shape=list(inputs.input_ids.shape)))
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
                    response_ids = generated[:, inputs.input_ids.shape[1]:]
                    response = processor.batch_decode(response_ids, skip_special_tokens=False,
                                                       clean_up_tokenization_spaces=False)[0]
                    result = parse_response(response, width, height)
                    pred, gt = result['pred_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    invalid += int(pred is None)
                    stream.write(json.dumps(dict(index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]), width=width, height=height, modality="T", thermal_pixels_sha256=pixel_sha, thermal_storage_mode=storage_mode,
                        gt_xyxy=gt, iou=iou, response=response,
                        response_token_ids=response_ids[0].cpu().tolist(), **result), ensure_ascii=False)+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                    if n % 20 == 0 or n == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            p['partial'].replace(p['final'])
        prior = metrics.get(dataset, {}).get(split, {})
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=p['full_n'], correct50=c50,
            correct70=c70, invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1), seconds=prior.get('seconds',0)+time.perf_counter()-started,
            seconds_excludes_prior_partial=bool(saved and not prior), resumed_records=saved,
            annotation_sha256=p['ann_hash'], prediction_file=str(p['final']))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
