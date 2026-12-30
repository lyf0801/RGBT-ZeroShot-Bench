#!/usr/bin/env python3
"""Thermal-only OP-HRG final-box evaluation; same RGB inference."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import time
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vendor/op-hrg_zenith/evaluation'))
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '5ced651d95a6190b885a4b1da562dbc014fd1a5a'

from datasets.rgbt_grounding import split_path
from ophrg_thermal_pixels_zenith import resolve_image,thermal_png
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def decode_boxes(text, width, height, phrase):
    from eval_base import extract_information_ophrg
    try:
        boxes, points, parsed = extract_information_ophrg(text, width / 1000, height / 1000)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        return None, 'malformed_final_answer:' + type(exc).__name__
    if len(boxes) != 1:
        return None, 'empty_or_multiple_final_boxes'
    box = boxes[0]
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        return None, 'invalid_final_coordinates'
    return box, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'checkpoints/ophrg-qwen3vl4b')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error('invalid shard-id/num-shards')
    if 'custom_official_rgb' in str(args.output):
        parser.error('Thermal results cannot be written to RGB output')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')

    required = ('config.json', 'generation_config.json', 'preprocessor_config.json',
                'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json',
                'integrity_verified.json')
    for name in required:
        if not (args.model / name).is_file():
            raise FileNotFoundError(args.model / name)
    manifest = json.loads((args.model / 'integrity_verified.json').read_text())
    if manifest.get('repo') != 'ksmehrab/op-hrg-qwen3vl4b-instruct' or manifest.get('revision') != REVISION:
        raise ValueError('Checkpoint does not match the pinned official OP-HRG-4B revision')
    weight_files = set(json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not weight_files.issubset(manifest.get('sha256', {})):
        raise ValueError('One or more checkpoint shards lack verified SHA256')
    for name in weight_files:
        if not (args.model / name).is_file():
            raise FileNotFoundError(args.model / name)

    plans, ann_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_count = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                image_path = resolve_image(args.data_root,record[0])
                if not str(record[3]).strip() or not image_path.is_file():
                    raise FileNotFoundError(f'Invalid record/image in {ann}: {record[0]}')
            ann_hashes[f'{dataset}/{split}'] = file_sha256(ann)
            plans.append((dataset, split, records, full_count, list(range(args.shard_id, len(records), args.num_shards))))
    planned = sum(len(item[4]) for item in plans)
    print(f'Preflight passed: {len(plans)} splits, {planned} records for rank {args.shard_id}/{args.num_shards}', flush=True)
    if args.check_only:
        return
    small_files = ('config.json', 'generation_config.json', 'preprocessor_config.json',
                   'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json',
                   'chat_template.jinja', 'merges.txt', 'vocab.json')
    checkpoint_config_hashes = {name: file_sha256(args.model / name) for name in small_files}
    official_files = ('evaluation/eval_base.py', 'training/prompts/ophrg_prompt.txt')
    official_hashes = {name: file_sha256(ROOT/'vendor/op-hrg_zenith'/name) for name in official_files}

    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = dict(
        model='ksmehrab/op-hrg-qwen3vl4b-instruct', revision=REVISION, checkpoint_integrity=manifest,
        checkpoint_config_hashes=checkpoint_config_hashes, official_file_hashes=official_hashes,
        model_category='specialist grounding MLLM; part-level and whole-object grounding',
        grounding_interface='official OP-HRG final answer boxes; SAM2 mask stage omitted for box-only evaluation',
        input_modality='T', preprocessing='original uint8 thermal first channel repeated3 lossless PNG; official BILINEAR resize to 1024x1024, then official processor',
        prompt=(ROOT/'vendor/op-hrg_zenith/training/prompts/ophrg_prompt.txt').read_text(),
        output='official final answer; normalized 0..1000 mapped using official integer rounding',
        precision='BF16 as in official inference code', generation={'do_sample': False, 'max_new_tokens': 2048},
        official_source_commit='eab9e30bb222a42e9a806177c1beb403a2e8b60c',
        decoding_note='Official greedy generation with use_cache=True and flash_attention_2',
        invalid_policy='malformed, out-of-range, empty or multiple final boxes count as misses; no clipping or GT selection',
        runtime_versions={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'flash-attn', 'qwen-vl-utils', 'accelerate')},
        evaluator_sha256=file_sha256(Path(__file__)), thermal_helper_sha256=file_sha256(ROOT/'scripts/ophrg_thermal_pixels_zenith.py'), annotations=ann_hashes, limit=args.limit,
        datasets=args.datasets, splits=args.splits,
        num_shards=args.num_shards, shard_id=args.shard_id,
        iou='float32 continuous xyxy; Acc@0.5 and Acc@0.7')
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        for key, value in protocol.items():
            if old.get(key) != value:
                raise ValueError(f'Protocol mismatch: {key}')
    else:
        atomic_json(protocol_path, protocol)

    for name,expected in manifest['sha256'].items():
        if file_sha256(args.model/name)!=expected:raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    print('Official checkpoint SHA256 checks passed',flush=True)

    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    torch.cuda.set_device(args.device)
    torch.manual_seed(1234)
    model = processor = None

    metrics_path = args.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for dataset, split, records, total, indices in plans:
        pred_path = args.output / dataset / f'{split}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(pred_path, repair_tail=True)
        if len(rows) > len(indices):
            raise ValueError(f'Too many cached rows: {pred_path}')
        correct50 = correct70 = invalid = count = 0
        iou_sum = 0.0
        for local_idx, row in enumerate(rows):
            index = indices[local_idx]
            record = records[index]
            gt = gt_box(record)
            if row.get('index') != index or row.get('filename') != record[0] or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt:
                raise ValueError(f'Resume sample mismatch: {pred_path}:{index}')
            if row.get('modality') != 'T':raise ValueError('Cached result is not thermal')
            png,pixel_sha=thermal_png(resolve_image(args.data_root,record[0]))
            if row.get('thermal_pixels_sha256')!=pixel_sha:raise ValueError('Cached thermal pixel mismatch')
            with Image.open(png) as im: width,height=im.size
            parsed,error=decode_boxes(row['response'],width,height,str(record[3]))
            if parsed!=row.get('pred_xyxy') or error!=row.get('parse_error'):raise ValueError('Cached parse mismatch')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
            count += 1
            correct50 += int(iou >= .5)
            correct70 += int(iou >= .7)
            invalid += int(pred is None)
            iou_sum += iou
        started = time.perf_counter()
        print(f'{dataset}/{split} rank={args.shard_id}: resuming {count}/{len(indices)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as stream:
            for local_idx in range(count, len(indices)):
                index = indices[local_idx]
                record = records[index]
                image_path = resolve_image(args.data_root,record[0])
                png,pixel_sha=thermal_png(image_path)
                with Image.open(png) as source:
                    image = source.convert('RGB')
                    width, height = image.size
                phrase = ' '.join(str(record[3]).split())
                prompt = protocol['prompt'].format(Question=phrase.lower().strip('.'))
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image.resize((1024, 1024), Image.Resampling.BILINEAR)}, {'type': 'text', 'text': prompt}]}]
                if model is None:
                    print(f'Loading OP-HRG-4B BF16 on {args.device}', flush=True)
                    model,loading_info = Qwen3VLForConditionalGeneration.from_pretrained(
                        str(args.model), dtype=torch.bfloat16, device_map={'': args.device},
                        local_files_only=True, attn_implementation='flash_attention_2',output_loading_info=True)
                    atomic_json(args.output/'loading_info.json',loading_info)
                    if any(loading_info.values()):raise ValueError(f'Non-exact checkpoint loading: {loading_info}')
                    model=model.eval()
                    processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True, padding_side='left')
                # Official evaluation resizes RGB to 1024 square before processing.
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, padding=True, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt').to(args.device)
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, max_new_tokens=2048, use_cache=True)
                generated = output[:, inputs.input_ids.shape[1]:]
                response = processor.batch_decode(generated, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)[0]
                prediction, parse_error = decode_boxes(response, width, height, phrase)
                gt = gt_box(record)
                iou = box_iou_float32(prediction, gt) if prediction else 0.0
                append_row(stream, dict(modality='T',thermal_pixels_sha256=pixel_sha,index=index, filename=record[0], caption=str(record[3]),
                    width=width, height=height, prompt=prompt, response=response,
                    pred_xyxy=prediction, parse_error=parse_error, gt_xyxy=gt, iou=iou,
                    image_grid_thw=inputs.image_grid_thw.detach().cpu().tolist(),
                    input_tokens=int(inputs.input_ids.shape[1]), generated_tokens=int(generated.shape[1])))
                count += 1
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(prediction is None)
                iou_sum += iou
                if count % 20 == 0 or count == len(indices):
                    print(f'{dataset}/{split} rank={args.shard_id} {count}/{len(indices)} Acc50={100*correct50/count:.2f} Acc70={100*correct70/count:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=count, shard_n=len(indices), full_split_n=total,
            complete=count == len(indices) and args.limit is None, selected_shard_complete=count == len(indices), correct50=correct50, correct70=correct70, invalid=invalid,
            acc50=correct50/max(count, 1), acc70=correct70/max(count, 1), mean_iou=iou_sum/max(count, 1),
            prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
