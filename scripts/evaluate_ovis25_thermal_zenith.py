#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official Ovis2.5 9B checkpoint."""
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
from ovis25_thermal_pixels_zenith import resolve_image,thermal_png
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'd73b2283ae2a930b7762f8d7b8b8a3f0f3b5c3bd'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def decode_boxes(text, width, height):
    # Parse only native Ovis <box>(x1,y1),(x2,y2)</box> tags.
    answer = text.rsplit('</think>', 1)[-1]
    boxes = re.findall(r'<box>\s*\(([^()]*)\)\s*,\s*\(([^()]*)\)\s*</box>', answer)
    if not boxes:
        return None, 'no_native_box'
    if len(boxes) != 1:
        return None, 'multiple_native_boxes'
    try:
        coords = [float(v.strip()) for part in boxes[0] for v in part.split(',')]
    except (TypeError, ValueError):
        return None, 'malformed_native_box'
    if len(coords) != 4 or not all(math.isfinite(v) for v in coords):
        return None, 'malformed_or_nonfinite_native_box'
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None, 'out_of_range_or_degenerate'
    return [x1*width, y1*height, x2*width, y2*height], None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/ovis2.5-9b')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.num_shards != 1 or a.shard_id != 0:p.error('Single GPU only')
    if 'custom_official_rgb' in str(a.output):p.error('Cannot write thermal results into RGB output')
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        p.error('Require num-shards >= 1 and 0 <= shard-id < num-shards')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    for name in ('config.json', 'generation_config.json', 'preprocessor_config.json',
                 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'ATH-MaaS/Ovis2.5-9B' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official Ovis2.5-9B revision')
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
                image_path = resolve_image(a.data_root,rec[0])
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
    from transformers import AutoModelForCausalLM

    settings = dict(model='ATH-MaaS/Ovis2.5-9B', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='T',
        preprocessing='official model.preprocess_inputs defaults: min_pixels=448*448, max_pixels=1792*1792; native dynamic; original thermal uint8 first channel repeated3 in lossless original-size PNG',
        prompt='Find the <ref>{expression}</ref> in the image. Please provide the bounding box coordinates.',
        output='official normalized 0..1 <box>(x1,y1),(x2,y2)</box>; require a single native box; no GT selection',
        precision='BF16', generation=dict(do_sample=False, max_new_tokens=1024, enable_thinking=False, enable_thinking_budget=False),
        invalid_policy='missing, malformed, nonfinite or out-of-range boxes count as misses',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()), thermal_helper_sha256=sha256(ROOT/'scripts/ovis25_thermal_pixels_zenith.py'), attention='official SDPA fallback; flash_attn unavailable', seed=0,
        annotations=hashes, limit=a.limit, num_shards=a.num_shards, shard_id=a.shard_id, iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(protocol, settings)
    torch.manual_seed(0)
    for name,expected in integrity['sha256'].items():
        if sha256(a.model/name)!=expected:raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    print('Official checkpoint SHA256 checks passed',flush=True)
    model = None
    metrics_path = a.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds, sp, records, total in plans:
        global_indices = list(range(a.shard_id, len(records), a.num_shards))
        records = [records[i] for i in global_indices]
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
            if row.get('index') != global_indices[i] or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt or row.get('caption') != str(rec[3]):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            if row.get('modality')!='T':raise ValueError('Cached row is not thermal')
            png,pixel_sha=thermal_png(resolve_image(a.data_root,rec[0]))
            if row.get('thermal_pixels_sha256')!=pixel_sha:raise ValueError('Thermal cache pixel mismatch')
            with Image.open(png) as im:w,h=im.size
            parsed,error=decode_boxes(row['response'],w,h)
            if parsed!=row.get('pred_xyxy') or error!=row.get('parse_error'):raise ValueError('Cached parse mismatch')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = resolve_image(a.data_root,rec[0])
                png,pixel_sha=thermal_png(image_path)
                with Image.open(png) as im:
                    image = im.convert('RGB')
                w, h = image.size
                phrase = ' '.join(str(rec[3]).split())
                prompt = f'Find the <ref>{phrase}</ref> in the image. Please provide the bounding box coordinates.'
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
                if model is None:
                    print(f'Loading Ovis2.5-9B BF16 on {a.device}',flush=True)
                    model,loading_info = AutoModelForCausalLM.from_pretrained(str(a.model), torch_dtype=torch.bfloat16,
                        trust_remote_code=True, low_cpu_mem_usage=True, local_files_only=True,output_loading_info=True)
                    atomic_json(a.output/'loading_info.json',loading_info)
                    if any(loading_info.values()):raise ValueError(f'Non-exact checkpoint loading: {loading_info}')
                    model=model.eval().to(a.device)
                ids, pixels, grids = model.preprocess_inputs(messages=messages,
                    add_generation_prompt=True, enable_thinking=False)
                ids = ids.to(a.device)
                pixels = pixels.to(device=a.device, dtype=torch.bfloat16)
                grids = grids.to(a.device)
                with torch.inference_mode():
                    output = model.generate(inputs=ids, pixel_values=pixels, grid_thws=grids,
                        enable_thinking=False, enable_thinking_budget=False,
                        do_sample=False, max_new_tokens=1024)
                response = model.text_tokenizer.decode(output[0], skip_special_tokens=True)
                pred, error = decode_boxes(response, w, h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(modality='T',thermal_pixels_sha256=pixel_sha,index=global_indices[i], filename=rec[0], caption=str(rec[3]),
                    width=w, height=h, grid_thws=grids.tolist(), prompt=prompt, response=response,
                    pred_xyxy=pred, parse_error=error, gt_xyxy=gt, iou=iou))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(pred is None); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total, shard_complete=n == len(records), shard_expected_n=len(records),
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n, 1),
            acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
