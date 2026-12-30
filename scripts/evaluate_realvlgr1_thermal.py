#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official RealVLG-R1 GSPO bbox-3B checkpoint."""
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
from realvlgr1_thermal_pixels import resolve_image, thermal_image
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1] / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'b1a3bf631285d3bf5bdaef90d8de07f1bb2bacc0'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


PROMPT = ('Predict the bounding box of the referred object in the image '
          'based on the instruction: "{expression}". '
          'First output the thinking process in <think></think> tags and then '
          'output the final answer in <answer></answer> tags. '
          'Follow the format: <think>thinking</think>\n'
          '<answer>(x_min,y_min),(x_max,y_max)</answer>')


def decode_boxes(text, width, height, phrase, input_width, input_height):
    # Official evaluation/eval_bbox.py parser, followed only by validity checking.
    answer = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    content = answer.group(1).strip() if answer else text.strip()
    content = re.sub(r"\s+", " ", content)
    pattern = re.compile(r"\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?\s*[,，]\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?")
    match = pattern.search(content)
    if not match:
        return None, 'no_official_answer_box'
    coords = list(map(float, match.groups()))
    if not all(math.isfinite(v) for v in coords) or coords[2] <= coords[0] or coords[3] <= coords[1]:
        return None, 'nonfinite_or_degenerate'
    # Official eval compares parsed coordinates directly to original-image GT.
    # Do not invent /1000 or resized-grid scaling for this checkpoint.
    return coords, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/realvlgr1-gspo-bbox-3b')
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
    if integrity.get('repo') != 'cslinfeili/RealVLG-R1_GSPO_Bbox_3B' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official RealVLG-R1 bbox revision')
    shard_names = set(json.loads((a.model / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shard_names.issubset(integrity.get('sha256', {})):
        raise ValueError('Not all model weight shards have a verified SHA256')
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
    if a.output.is_relative_to((ROOT / 'runs/custom_official_rgb').resolve()):
        p.error('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    settings = dict(model='cslinfeili/RealVLG-R1_GSPO_Bbox_3B', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='T first stored uint8 channel repeated3',
        preprocessing='official AutoProcessor default image processor; original-size repeated thermal channels via qwen_vl_utils.process_vision_info; dynamic resolution',
        source_commit='3dfab4821cab13f64f41988c1849f7aaab5b1484',
        prompt=PROMPT,
        output='official answer-tag tuple parser (full-text fallback); original-image pixel xyxy, as in official eval_bbox.py; no scaling or clipping',
        precision='BF16', generation=dict(do_sample=False, use_cache=True, max_new_tokens=512),
        attention='official flash_attention_2',
        invalid_policy='missing/malformed/nonfinite/degenerate box counts as miss; official parser retains coordinates without clipping',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'qwen-vl-utils', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()),
        thermal_helper_sha256=sha256(ROOT / 'scripts/realvlgr1_thermal_pixels.py'),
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
            if row.get('modality') != 'T' or row.get('index') != i or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt or row.get('caption') != str(rec[3]):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        if n < len(records) and model is None:
            model, loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(a.model), torch_dtype=torch.bfloat16, device_map={'': a.device},
                local_files_only=True, output_loading_info=True, attn_implementation='flash_attention_2')
            if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                raise ValueError(loading)
            model.eval()
            atomic_json(a.output / 'loading_info.json', loading)
            print('Strict checkpoint loading passed', flush=True)
            processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True, padding_side='left')
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = resolve_image(a.data_root, rec[0])
                image, pixel_sha = thermal_image(image_path)
                w, h = image.size
                phrase = str(rec[3]).strip()
                prompt = PROMPT.format(expression=phrase)
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                    padding=True, padding_side='left', return_tensors='pt').to(a.device)
                with torch.inference_mode():
                    output = model.generate(**inputs, use_cache=True, do_sample=False, max_new_tokens=512,
                        pad_token_id=processor.tokenizer.eos_token_id)
                generated = output[:, inputs.input_ids.shape[1]:]
                response = processor.batch_decode(generated, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)[0]
                input_h = int(inputs['image_grid_thw'][0, 1]) * processor.image_processor.patch_size
                input_w = int(inputs['image_grid_thw'][0, 2]) * processor.image_processor.patch_size
                pred, error = decode_boxes(response, w, h, phrase, input_w, input_h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(index=i, filename=rec[0], caption=str(rec[3]),
                    modality='T', thermal_pixels_sha256=pixel_sha,
                    width=w, height=h, input_width=input_w, input_height=input_h, prompt=prompt, response=response,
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
