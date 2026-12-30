#!/usr/bin/env python3
"""Single-GPU non-thinking thermal-only zero-shot grounding with the official GLM-4.6V-Flash-9B checkpoint."""
import argparse
import os
import numpy as np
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

DATA_HOME = Path(os.environ.get('GLM46V_DATA_HOME', str(ROOT.parents[1])))
DATA = DATA_HOME / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '411bb4d77144a3f03accbf4b780f5acb8b7cde4e'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


PROMPT = 'Please pinpoint the bounding box [[x1,y1,x2,y2], …] in the image as per the given description. {expression}'

def decode_boxes(text, width, height):
    # Only final-answer coordinates are eligible; never select from reasoning using GT.
    if '</think>' in text:
        answer = text.rsplit('</think>', 1)[-1]
    elif '<think>' in text:
        return None, 'unfinished_thinking'
    else:
        answer = text
    tagged = re.findall(r'<\|begin_of_box\|>(.*?)<\|end_of_box\|>', answer, re.S)
    regions = tagged if tagged else [answer]
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    pattern = r'[\[(<]\s*(' + number + r')\s*,\s*(' + number + r')\s*,\s*(' + number + r')\s*,\s*(' + number + r')\s*[\])>]'
    matches = [box for region in regions for box in re.findall(pattern, region)]
    if len(matches) != 1:
        return None, 'missing_or_multiple_final_boxes'
    coords = list(map(float, matches[0]))
    x1,y1,x2,y2 = coords
    if not all(math.isfinite(v) for v in coords) or not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return None, 'out_of_range_or_degenerate'
    return [x1*width/1000, y1*height/1000, x2*width/1000, y2*height/1000], None


def resolve_thermal(path):
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            relocated = DATA_HOME/target[len('../../'): ]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def thermal_triplicate(path):
    with Image.open(path) as stream:
        mode = stream.mode
        if mode not in ('L', 'RGB', 'RGBA'):
            raise ValueError(f'Unsupported thermal mode {mode}: {path}')
        pixels = np.asarray(stream)
    channel = pixels[..., 0] if pixels.ndim == 3 else pixels
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError(f'Expected original stored uint8 thermal channel: {path}')
    pixels = np.ascontiguousarray(np.repeat(channel[..., None], 3, axis=2))
    return Image.fromarray(pixels), mode, hashlib.sha256(pixels.tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/glm-4.6v-flash-9b')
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
    historical = ROOT / 'runs/custom_official_rgb'
    if a.output.resolve().is_relative_to(historical.resolve()):
        p.error('Thermal evaluation cannot write inside historical RGB output directories')
    print('Mode: non-thinking; modality: T (uint8 channel repeated 3x); one model on ' + a.device, flush=True)
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    for name in ('config.json', 'generation_config.json', 'preprocessor_config.json',
                 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'zai-org/GLM-4.6V-Flash' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official GLM-4.6V-Flash revision')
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
                image_path = a.data_root / 'rgbtvg/rgbtvg-images/all/ir' / rec[0]
                resolve_thermal(image_path)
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
    from transformers import Glm4vForConditionalGeneration, AutoProcessor

    settings = dict(model='zai-org/GLM-4.6V-Flash', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='T', thinking_mode='disabled', thermal_encoding='stored uint8 first channel repeated 3x, no value rescaling before official processor',
        preprocessing='official GLM-4.6V AutoProcessor; original-resolution triplicated thermal; native dynamic resolution, no external resize',
        source_commit='11201646b9233db4068b7a98f0122a7f6ce85098',
        prompt=PROMPT,
        output='official normalized0..1000 xyxy; final answer only; exactly one box; no GT selection',
        precision='BF16', generation=dict(max_new_tokens=8192, other_parameters='official checkpoint generation_config.json', thinking='official enable_thinking=False; template adds /nothink and empty thinking prefix'),
        attention='official Transformers default SDPA',
        invalid_policy='benchmark single-box parser: missing/multiple/malformed/nonfinite/out-of-range/degenerate counts as miss; no clipping',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'huggingface-hub', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()), rgb_evaluator_sha256=sha256(ROOT/'scripts/evaluate_glm46v_nothinking.py'),
        bootstrap_sha256=sha256(ROOT/'scripts/glm46v_nothinking_thermal_bootstrap.py'),
        annotations=hashes, limit=a.limit, seed='sha256(dataset/split/global_index) first32bits', iou='float32 continuous xyxy; >=0.5 and >=0.7')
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
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        if n < len(records) and model is None:
            model, loading = Glm4vForConditionalGeneration.from_pretrained(
                str(a.model), dtype='auto', device_map={'': a.device},
                local_files_only=True, output_loading_info=True)
            if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                raise ValueError(loading)
            model.eval()
            loading = {k: sorted(v) if isinstance(v, set) else v for k, v in loading.items()}
            atomic_json(a.output / 'loading_info.json', loading)
            atomic_json(a.output / 'runtime_model_config.json', dict(dtype=str(model.dtype), attention=model.config._attn_implementation, processor='official auto', generation=model.generation_config.to_dict()))
            print('Strict checkpoint loading passed', flush=True)
            processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True)
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = a.data_root / 'rgbtvg/rgbtvg-images/all/ir' / rec[0]
                image_path = resolve_thermal(image_path)
                image, stored_mode, pixel_sha256 = thermal_triplicate(image_path)
                w, h = image.size
                phrase = str(rec[3])
                prompt = PROMPT.format(expression=phrase)
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
                inputs = processor.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt').to(a.device)
                inputs.pop('token_type_ids', None)  # Official GLM-4.6V quick-start.
                sample_seed = int(hashlib.sha256(f'{ds}/{sp}/{i}'.encode()).hexdigest()[:8], 16)
                torch.manual_seed(sample_seed)
                if str(a.device).startswith('cuda'):
                    torch.cuda.synchronize(a.device)
                inference_started = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=8192)
                if str(a.device).startswith('cuda'):
                    torch.cuda.synchronize(a.device)
                inference_seconds = time.perf_counter() - inference_started
                generated_tokens = int(output.shape[1] - inputs['input_ids'].shape[1])
                response = processor.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=False)
                grid = inputs.get('image_grid_thw')
                pred, error = decode_boxes(response, w, h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(index=i, filename=rec[0], caption=str(rec[3]),
                    width=w, height=h, input_modality='T', thermal_stored_mode=stored_mode, thermal_triplicate_sha256=pixel_sha256, grid_thws=grid.tolist() if grid is not None else None, sample_seed=sample_seed, prompt=prompt, response=response, thinking_mode='disabled', generated_tokens=generated_tokens, inference_seconds=inference_seconds,
                    pred_xyxy=pred, parse_error=error, gt_xyxy=gt, iou=iou))
                if n == 0:
                    print(f'First prediction: tokens={generated_tokens} generation={inference_seconds:.2f}s parse_error={error} box={pred}', flush=True)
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
