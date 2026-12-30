#!/usr/bin/env python3
"""Vision-R1 official Qwen2.5-VL grounding evaluation on thermal-only RGBT datasets."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from PIL import Image
from qwen_vl_utils import process_vision_info
from visionr1_protocol import build_prompt, parse_response
from verify_mllm_zero_shot import box_iou_float32
from visionr1_thermal_pixels import thermal_png, resolve_image

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = 'ae01b49ed9f1325b0e6805837e05afc40f3a796a'
CODE_REVISION = 'f1b31751a40b65f34b858a26c7eed77bd71f76c5'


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
                decoded = parse_response(row['response'], row['width'], row['height'],
                                         row['input_width'], row['input_height'])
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
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/vision-r1')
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
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    protocol_path = args.output/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'JefferyZhan/Qwen2.5-VL-7B-Instruct-Vision-R1' or integrity.get('revision') != MODEL_REVISION:
        raise ValueError('Unexpected checkpoint repository/revision')
    expected = set(json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(integrity['sha256']):
        raise ValueError('Incomplete checkpoint SHA256 verification')
    settings = dict(model='JefferyZhan/Qwen2.5-VL-7B-Instruct-Vision-R1', checkpoint_integrity=integrity,
        official_model_card_revision=MODEL_REVISION,
        official_code_revision=CODE_REVISION,
        official_inference_sha256=sha256(ROOT/'vendor/Griffon/Vision-R1/eval/inference.py'),
        official_eval_sha256=sha256(ROOT/'vendor/Griffon/Vision-R1/eval/eval_localization.py'),
        evaluator_sha256=sha256(Path(__file__)),
        runtime_versions={n:importlib.metadata.version(n) for n in ('torch','transformers','qwen-vl-utils','accelerate')},
        parser_sha256=sha256(ROOT/'scripts/visionr1_protocol.py'),
        processor_configuration_sha256={name:sha256(args.checkpoint/name) for name in
            ('config.json','preprocessor_config.json','tokenizer_config.json','added_tokens.json',
             'generation_config.json','chat_template.json','special_tokens_map.json')},
        rgb_only=False, modality='thermal', thermal_conversion='original uint8 first channel repeat3; lossless PNG; no external resize', data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()), target_dataset_training=False, record_limit=args.limit,
        preprocessing='official Vision-R1 inference.py: process_vision_info and AutoProcessor(use_fast=True,min_pixels=28*28,max_pixels=12800*28*28); original-size thermal repeat3 dynamic aspect ratio',
        precision='official Transformers BF16; flash attention unavailable here, default SDPA; no quantization',
        prompt=build_prompt('{expression}'),
        generation=dict(max_new_tokens=1024, other_parameters='checkpoint generation_config unchanged', seed=20),
        parsing='official JSON/fallback bbox parser; inference.py pixel coordinates mapped using actual image_grid_thw times patch_size to original width/height; no GT selection',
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
                resolve_image(args.data_root, rec[0])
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
                import random, numpy as np
                random.seed(20); np.random.seed(20); torch.manual_seed(20); torch.cuda.manual_seed_all(20)
                processor = AutoProcessor.from_pretrained(args.checkpoint, use_fast=True,
                    min_pixels=28*28, max_pixels=12800*28*28, local_files_only=True)
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    args.checkpoint, torch_dtype='auto', device_map=args.device,
                    local_files_only=True, output_loading_info=True)
                model, loading_info = model
                if any(loading_info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                    raise RuntimeError(f'Checkpoint loading mismatch: {loading_info}')
                model.eval()
                if any(p.is_meta for p in model.parameters()):
                    raise RuntimeError('Checkpoint contains unresolved meta parameters')
                size = processor.image_processor.size
                atomic_json(args.output/'model_runtime.json', dict(
                    parameter_count=sum(v.numel() for v in model.parameters()), loading_info=loading_info,
                    weight_dtype=str(next(model.parameters()).dtype),
                    attention=model.config._attn_implementation,
                    processor_class=type(processor.image_processor).__name__, processor_size=dict(size),
                    processor_config=processor.image_processor.to_dict(),
                    generation_config=model.generation_config.to_dict(),
                    unresolved_meta_parameters=sum(int(p.is_meta) for p in model.parameters())))
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image, thermal_hash = thermal_png(resolve_image(args.data_root, rec[0]))
                    with Image.open(image) as source:
                        rgb = source.convert('RGB')
                    width, height = rgb.size
                    messages = [dict(role='user', content=[dict(type='image',image=str(image)),
                        dict(type='text',text=build_prompt(str(rec[3])))])]
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    image_inputs, _ = process_vision_info(messages)
                    inputs = processor(text=[prompt], images=image_inputs, padding=True, return_tensors='pt').to(model.device)
                    input_height = int(inputs['image_grid_thw'][0][1]) * processor.image_processor.patch_size
                    input_width = int(inputs['image_grid_thw'][0][2]) * processor.image_processor.patch_size
                    if not (args.output/'first_input_geometry.json').exists():
                        atomic_json(args.output/'first_input_geometry.json', dict(
                            original_size=[width,height], image_grid_thw=inputs['image_grid_thw'].cpu().tolist(),
                            patch_size=getattr(processor.image_processor,'patch_size',14),
                            input_ids_shape=list(inputs.input_ids.shape)))
                    with torch.inference_mode():
                        generated = model.generate(**inputs, use_cache=True, max_new_tokens=1024)
                    response_ids = generated[:,inputs.input_ids.shape[1]:]
                    response = processor.batch_decode(response_ids, skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False)[0]
                    result = parse_response(response, width, height, input_width, input_height)
                    pred, gt = result['pred_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    invalid += int(pred is None)
                    stream.write(json.dumps(dict(index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]), width=width, height=height, thermal_rgb_sha256=thermal_hash,
                        input_width=input_width, input_height=input_height,
                        gt_xyxy=gt, iou=iou, response=response,
                        response_token_ids=response_ids[0].cpu().tolist(),
                        completion=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0], **result), ensure_ascii=False)+'\n')
                    stream.flush()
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
