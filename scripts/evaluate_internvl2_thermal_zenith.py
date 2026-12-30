#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official InternVL2 8B checkpoint."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import math
import re
import time
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = ROOT.parents[1]

def thermal_path(root, name):
    """Resolve a thermal image, including migrated absolute symlinks."""
    path = root / 'rgbtvg/rgbtvg-images/all/ir' / name
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            migrated = HOME / target[len('../../'):]
            if migrated.is_file():
                return migrated
    raise FileNotFoundError(path)

def thermal_image(path):
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError(f'Expected uint8 single-channel thermal image: {path}')
    array = np.ascontiguousarray(np.repeat(array[..., None], 3, axis=2))
    return Image.fromarray(array), hashlib.sha256(array.tobytes()).hexdigest()

import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = HOME / 'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '6fb9ad6924f69424e57fab2ab061d707688f0296'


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
    # Official REC parser: first bracketed xyxy, /1000 if sum >= 4.
    matches = re.findall(r'\[*\[(.*?),(.*?),(.*?),(.*?)\]\]*', text)
    if not matches:
        return None, 'no_native_box'
    try:
        coords = [float(v) for v in matches[0]]
    except (TypeError, ValueError):
        return None, 'malformed_native_box'
    if not all(math.isfinite(v) for v in coords):
        return None, 'nonfinite_native_box'
    if sum(coords) >= 4:
        coords = [v / 1000 for v in coords]
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None, 'out_of_range_or_degenerate'
    return [x1*width, y1*height, x2*width, y2*height], None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/internvl2-8b')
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
    if a.num_shards < 1 or not 0 <= a.shard_id < a.num_shards:
        p.error('Require num-shards >= 1 and 0 <= shard-id < num-shards')
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    for name in ('config.json', 'generation_config.json', 'preprocessor_config.json',
                 'tokenizer_config.json', 'tokenizer.model', 'model.safetensors.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'OpenGVLab/InternVL2-8B' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official InternVL2-8B revision')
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
                image_path = thermal_path(a.data_root, rec[0])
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
    from transformers import AutoModel, AutoTokenizer
    from internvl2_preprocess import build_transform, dynamic_preprocess
    try:
        import flash_attn
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'InternVL2 requires FlashAttention2 to match the official loading example. '
            'Start with bash scripts/custom_tasks/internvl2_t_zenith.sh using its isolated runtime.'
        ) from exc

    settings = dict(model='OpenGVLab/InternVL2-8B', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='T',
        preprocessing='official ImageNet normalization on uint8 thermal channel repeated to RGB; 448px dynamic tiles max_num=12 plus thumbnail',
        prompt='Please provide the bounding box coordinate of the region this sentence describes: <ref>{expression}</ref>',
        output='official REC first native bracketed xyxy, /1000 if sum>=4; no GT selection',
        precision='BF16', generation=dict(do_sample=False, max_new_tokens=100, min_new_tokens=1, num_beams=1),
        invalid_policy='missing, malformed, nonfinite or out-of-range boxes count as misses',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'timm', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()), preprocessing_sha256=sha256(ROOT/'scripts/internvl2_preprocess.py'),
        attention='official use_flash_attn=True; vision FlashAttention and InternLM2FlashAttention2; eager fallback forbidden',
        flash_attention_version=flash_attn.__version__,
        annotations=hashes, limit=a.limit, num_shards=a.num_shards, shard_id=a.shard_id, iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(protocol, settings)
    model, loading = AutoModel.from_pretrained(str(a.model), torch_dtype=torch.bfloat16,
        trust_remote_code=True, use_flash_attn=True, low_cpu_mem_usage=True,
        local_files_only=True, output_loading_info=True)
    atomic_json(a.output / 'loading_info.json', loading)
    if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError('Checkpoint loading mismatch; see loading_info.json')
    model = model.eval().to(a.device)
    vision_attentions = [layer.attn for layer in model.vision_model.encoder.layers]
    language_attentions = [layer.attention for layer in model.language_model.model.layers]
    attention_check = dict(
        flash_attention_version=flash_attn.__version__,
        flash_attention_module=flash_attn.__file__,
        vision_layers=len(vision_attentions),
        vision_flash_layers=sum(bool(getattr(layer, 'use_flash_attn', False)) for layer in vision_attentions),
        language_layers=len(language_attentions),
        language_flash_layers=sum(type(layer).__name__ == 'InternLM2FlashAttention2' for layer in language_attentions),
        language_attention_implementation=model.language_model.config.attn_implementation,
    )
    attention_check['passed'] = bool(
        attention_check['vision_layers']
        and attention_check['vision_layers'] == attention_check['vision_flash_layers']
        and attention_check['language_layers']
        and attention_check['language_layers'] == attention_check['language_flash_layers']
        and attention_check['language_attention_implementation'] == 'flash_attention_2'
    )
    atomic_json(a.output / 'attention_backend.json', attention_check)
    if not attention_check['passed']:
        raise RuntimeError('Official FlashAttention2 was not enabled in every layer; see attention_backend.json')
    print(
        f"FlashAttention2 {flash_attn.__version__} active: "
        f"vision {attention_check['vision_flash_layers']}/{attention_check['vision_layers']}, "
        f"language {attention_check['language_flash_layers']}/{attention_check['language_layers']}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(a.model), trust_remote_code=True,
        use_fast=False, local_files_only=True)
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    assert image_size == 448 and model.config.use_thumbnail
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
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path = thermal_path(a.data_root, rec[0])
                image, pixel_sha = thermal_image(image_path)
                w, h = image.size
                phrase = ' '.join(str(rec[3]).split())
                prompt = f'Please provide the bounding box coordinate of the region this sentence describes: <ref>{phrase}</ref>'
                transform = build_transform(image_size)
                tiles = dynamic_preprocess(image, image_size=image_size, use_thumbnail=True, max_num=12)
                pixels = torch.stack([transform(tile) for tile in tiles]).to(device=a.device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    response = model.chat(tokenizer, pixels, prompt,
                        dict(do_sample=False, num_beams=1, max_new_tokens=100, min_new_tokens=1))
                pred, error = decode_boxes(response, w, h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(modality='T', thermal_pixels_sha256=pixel_sha, index=global_indices[i], filename=rec[0], caption=str(rec[3]),
                    width=w, height=h, num_tiles=int(pixels.shape[0]), tile_size=image_size, prompt=prompt, response=response,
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
