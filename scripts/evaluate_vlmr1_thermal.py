#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official VLM-R1 REC-3B checkpoint."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import re
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from vlmr1_thermal_pixels import resolve_image, thermal_png

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'b9a4c5aa915faddc7e129c3f61d630ceef73a911'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


PROMPT = 'Please provide the bounding box coordinate of the region this sentence describes: {expression}. First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. Output the final answer in JSON format.'


def decode_boxes(text, width, height, phrase, input_width, input_height):
    # Exact official test_rec_r1.py extraction, restricted to the answer tag.
    answer = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    box = re.search(r'\{.*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)]\s*.*\}', answer.group(1), re.DOTALL) if answer else None
    if box is None:
        return None, 'no_official_answer_box'
    x1,y1,x2,y2 = map(int, box.groups())
    if x2 <= x1 or y2 <= y1:
        return None, 'nonpositive_box'
    # Official June 2025 post-resize operation; no clipping.
    return [x1*width/input_width,y1*height/input_height,
            x2*width/input_width,y2*height/input_height], None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/vlmr1-rec-3b')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    for name in ('config.json', 'generation_config.json', 'preprocessor_config.json',
                 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'omlab/Qwen2.5VL-3B-VLM-R1-REC-500steps' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official VLM-R1 REC revision')
    shard_names = set(json.loads((a.model / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shard_names.issubset(integrity.get('sha256', {})):
        raise ValueError('Not all model weight shards have a verified SHA256')
    for name in sorted(shard_names):
        if sha256(a.model/name) != integrity['sha256'][name]:
            raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    plans, hashes = [], {}
    for ds in a.datasets:
        for sp in a.splits:
            ann = split_path(a.split_root, ds, sp)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
                image_path = resolve_image(a.data_root, rec[0])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
            hashes[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds, sp, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return

    a.output = a.output.resolve()
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    settings = dict(model='omlab/Qwen2.5VL-3B-VLM-R1-REC-500steps', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='thermal',
        thermal_conversion='original uint8 first channel repeat3; lossless PNG; no external resize',
        thermal_converter_sha256=sha256(ROOT/'scripts/vlmr1_thermal_pixels.py'),
        data_root=str(a.data_root.resolve()), split_root=str(a.split_root.resolve()),
        preprocessing='official Qwen2VLImageProcessor use_fast=False defaults; original-size thermal repeat3 and dynamic-resolution image processing',
        source_commit='90052f478646e38bc67363862f699b7afca6b337',
        prompt=PROMPT,
        output='official answer-tag integer JSON box and resized-image pixel coordinates; inverse resize; no clipping or GT selection',
        precision='BF16', generation=dict(do_sample=False, use_cache=True, max_new_tokens=256),
        attention='SDPA fallback to official optional flash_attention_2; unchanged model layers',
        invalid_policy='missing/malformed/degenerate answer box counts as miss; official parser keeps coordinates without clipping',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'qwen-vl-utils', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()),
        annotations=hashes, limit=a.limit, iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(protocol, settings)
    model = processor = None
    metrics_path = a.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds, sp, records, total in plans:
        pred_path = a.output / ds / f'{sp}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(pred_path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {pred_path}')
        n = c50 = c70 = invalid = 0
        iou_sum = 0.0
        for i, row in enumerate(rows):
            rec = records[i]
            gt = gt_box(rec)
            if row.get('index') != i or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt or row.get('caption') != str(rec[3]):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            decoded, error = decode_boxes(row['response'], row['width'], row['height'], str(rec[3]), row['input_width'], row['input_height'])
            if pred != decoded or row.get('parse_error') != error:
                raise ValueError(f'Resume coordinate mismatch: {pred_path}:{i}')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou-row['iou']) > 1e-5:
                raise ValueError(f'Resume IoU mismatch: {pred_path}:{i}')
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        if n < len(records) and model is None:
            model, loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(a.model), torch_dtype=torch.bfloat16, device_map={'': a.device},
                local_files_only=True, output_loading_info=True, attn_implementation='sdpa')
            if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                raise ValueError(loading)
            model.eval()
            atomic_json(a.output/'loading_info.json', loading)
            print('Strict checkpoint loading passed', flush=True)
            processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True, use_fast=False)
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = resolve_image(a.data_root, rec[0])
                image_path, thermal_hash = thermal_png(image_path)
                with Image.open(image_path) as im:
                    image = im.convert('RGB')
                w, h = image.size
                phrase = str(rec[3])
                prompt = PROMPT.format(expression=phrase)
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': str(image_path)}, {'type': 'text', 'text': prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                    padding=True, padding_side='left', return_tensors='pt').to(a.device)
                with torch.inference_mode():
                    output = model.generate(**inputs, use_cache=True, do_sample=False, max_new_tokens=256)
                generated = output[:, inputs.input_ids.shape[1]:]
                response = processor.batch_decode(generated, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)[0]
                input_h = int(inputs['image_grid_thw'][0, 1]) * processor.image_processor.patch_size
                input_w = int(inputs['image_grid_thw'][0, 2]) * processor.image_processor.patch_size
                pred, error = decode_boxes(response, w, h, phrase, input_w, input_h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(index=i, filename=rec[0], caption=str(rec[3]),
                    width=w, height=h, thermal_rgb_sha256=thermal_hash, input_width=input_w, input_height=input_h, prompt=prompt, response=response,
                    pred_xyxy=pred, parse_error=error, gt_xyxy=gt, iou=iou))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(pred is None); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total,
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n, 1),
            acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
