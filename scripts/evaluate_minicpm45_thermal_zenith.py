#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official MiniCPM-V-4_5 checkpoint."""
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

DATA = ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
from minicpm45_thermal_pixels_zenith import resolve_image,thermal_png
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'daef484c35ec93210ec93c5e901f8f3e9b78ee34'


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
    answer = text.rsplit('</think>', 1)[-1]
    if '<think>' in answer:
        return None, 'unfinished_thinking'
    tags = re.findall(r'<box>(.*?)</box>', answer, re.S)
    if len(tags) != 1:
        return None, 'missing_or_multiple_native_boxes'
    parts = tags[0].split()
    if len(parts) != 4 or not all(v.isdigit() for v in parts):
        return None, 'malformed_native_box'
    x1,y1,x2,y2 = map(int, parts)
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return None, 'out_of_range_or_degenerate'
    return [x1*width/1000,y1*height/1000,x2*width/1000,y2*height/1000], None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/minicpm-v-4_5')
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
                 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'openbmb/MiniCPM-V-4_5' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official MiniCPM-V-4_5 revision')
    shard_names = set(json.loads((a.model / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shard_names.issubset(integrity.get('sha256', {})):
        raise ValueError('Not all model weight shards have a verified SHA256')
    for name,h in integrity['sha256'].items():
        if sha256(a.model/name)!=h:raise ValueError('Checkpoint SHA mismatch: '+name)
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
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from transformers import AutoModel, AutoTokenizer, AutoProcessor

    settings = dict(model='openbmb/MiniCPM-V-4_5', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='T only; uint8 first channel repeated3 lossless original-size PNG', thermal_runtime_sha256=sha256(ROOT/'scripts/minicpm45_thermal_pixels_zenith.py'),
        preprocessing='official model.chat + MiniCPMVProcessor; scale_resolution=448, max_slice_nums=9, use_image_id=True; no resize override',
        prompt='Please provide the bounding box coordinate of the region this sentence describes: <ref>{expression}</ref>',
        output='official <box>x1 y1 x2 y2</box> integer 0..1000 xyxy; one native box; no GT selection',
        precision='BF16', generation=dict(sampling=True, max_new_tokens=1024, max_inp_length=8192, use_image_id=True, enable_thinking=False, temperature=0.7, top_p=0.8, top_k=100, repetition_penalty=1.03),
        invalid_policy='missing, malformed, nonfinite or out-of-range boxes count as misses',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()), attention='official SDPA LLM and native eager vision fallback', seed='sha256(dataset/split/global_index) first 32 bits per sample',
        annotations=hashes, limit=a.limit, num_shards=a.num_shards, shard_id=a.shard_id, iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Protocol mismatch: {k}')
    else:
        atomic_json(protocol, settings)
    pending=any(len(read_rows(a.output/ds/f'{sp}_predictions.jsonl',repair_tail=True))<len(range(a.shard_id,len(records),a.num_shards)) for ds,sp,records,_ in plans)
    if pending:
        torch.manual_seed(0)
        tokenizer = AutoTokenizer.from_pretrained(str(a.model), trust_remote_code=True, local_files_only=True)
        processor = AutoProcessor.from_pretrained(str(a.model), trust_remote_code=True, local_files_only=True)
        model, loading = AutoModel.from_pretrained(str(a.model), trust_remote_code=True,
            attn_implementation='sdpa', torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            local_files_only=True, output_loading_info=True)
        atomic_json(a.output / 'loading_info.json', loading)
        if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError('Checkpoint loading mismatch; see loading_info.json')
        model = model.eval().to(a.device)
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
            if row.get('modality')!='T':raise ValueError('Nonthermal cache')
            gt = gt_box(rec)
            if row.get('index') != global_indices[i] or row.get('filename') != rec[0] or row.get('gt_xyxy') != gt or row.get('caption') != str(rec[3]):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            if decode_boxes(row['response'],row['width'],row['height'])[0]!=pred:raise ValueError('Cached parse mismatch')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        started = time.perf_counter()
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        with pred_path.open('a', encoding='utf-8') as out:
            for i in range(n, len(records)):
                rec = records[i]
                image_path,pixels_sha = thermal_png(resolve_image(a.data_root,rec[0]))
                with Image.open(image_path) as im:
                    image = im.convert('RGB')
                w, h = image.size
                phrase = ' '.join(str(rec[3]).split())
                prompt = f'Please provide the bounding box coordinate of the region this sentence describes: <ref>{phrase}</ref>'
                messages = [{'role': 'user', 'content': [prompt, image]}]
                sample_seed = int(hashlib.sha256(f'{ds}/{sp}/{global_indices[i]}'.encode()).hexdigest()[:8], 16)
                torch.manual_seed(sample_seed)
                with torch.inference_mode():
                    response = model.chat(image=None, msgs=messages, tokenizer=tokenizer,
                        processor=processor, sampling=True, max_new_tokens=1024,
                        max_inp_length=8192, use_image_id=True, enable_thinking=False)
                pred, error = decode_boxes(response, w, h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(index=global_indices[i], filename=rec[0], caption=str(rec[3]),
                    width=w, height=h, modality='T',thermal_pixels_sha256=pixels_sha,sample_seed=sample_seed, prompt=prompt, response=response,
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
