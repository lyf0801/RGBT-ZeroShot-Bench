#!/usr/bin/env python3
"""MiniGPT-v2 official REC generation; thermal-only, target-domain zero-shot."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
from minigptv2_thermal_pixels_zenith import resolve_image,thermal_png
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
COMMIT = 'd94738a7626ec43eba6c2cddf3cd2043f1a9689a'

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def parse_box(answer, width, height):
    answer = answer.replace('<unk>', '').replace(' ', '').strip()
    match = re.match(r'\{<(\d{1,3})><(\d{1,3})><(\d{1,3})><(\d{1,3})>\}', answer)
    if match is None:
        return None
    coords = [int(x) for x in match.groups()]
    if any(x > 100 for x in coords) or coords[2] <= coords[0] or coords[3] <= coords[1]:
        return None
    return [coords[0] * width / 100, coords[1] * height / 100,
            coords[2] * width / 100, coords[3] * height / 100]

def ground_truth(rec):
    x, y, w, h = map(int, rec[2])
    return [x, y, x + w, y + h]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/minigpt-v2/checkpoint_stage3.pth')
    p.add_argument('--llama-model', type=Path, default=ROOT / 'checkpoints/llama2-7b-chat')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    for path in [a.checkpoint, a.llama_model / 'tokenizer.model', a.llama_model / 'config.json']:
        if not path.is_file():
            raise FileNotFoundError(path)
    vendor = ROOT / 'vendor/MiniGPT-4'
    commit = subprocess.check_output(['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f'Unexpected MiniGPT source revision: {commit}')
    plans = []
    annotations = {}
    for dataset in a.datasets:
        for split in a.splits:
            ann = split_path(a.split_root, dataset, split)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                image = resolve_image(a.data_root,rec[0])
                if not image.is_file():
                    raise FileNotFoundError(image)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression: {ann}')
            annotations[f'{dataset}/{split}'] = sha256(ann)
            plans.append((dataset, split, records, full_n))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(model='MiniGPT-v2 stage3 (Llama-2-Chat-7B)', source_commit=commit,
                    checkpoint_sha256=sha256(a.checkpoint),
                    base_model_integrity=json.loads((a.llama_model / 'integrity_verified.json').read_text()),
                    input_size=[448, 448], input_modality='T uint8 first channel repeated3 lossless original-size PNG', evaluator_sha256=sha256(Path(__file__)),thermal_runtime_sha256=sha256(ROOT/'scripts/minigptv2_thermal_pixels_zenith.py'), low_resource=False,
                    generation=dict(max_new_tokens=20, do_sample=False, num_beams=1),
                    prompt='[refer] give me the location of {phrase}', coordinate_grid=100,
                    iou='project float32 continuous xyxy; >=0.5 and >=0.7',
                    invalid_policy='count as miss; no resampling', limit=a.limit,
                    data_root=str(a.data_root.resolve()), annotations=annotations)
    for name,h in manifest['base_model_integrity']['sha256'].items():
        if sha256(a.llama_model/name)!=h:raise ValueError('Base SHA mismatch: '+name)
    protocol = a.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for k, value in manifest.items():
            if old.get(k) != value:
                raise ValueError(f'Protocol mismatch: {k}; use a separate output directory for a changed protocol')
    else:
        atomic_json(protocol, manifest)
    pending=any(len(read_rows(a.output/ds/f'{sp}_predictions.jsonl',repair_tail=True))<len(records) for ds,sp,records,_ in plans)
    if pending:
        os.environ.setdefault('TORCH_HOME', str(ROOT / 'checkpoints/groundinggpt-aux/torch'))
        sys.path.insert(0, str(vendor))
        from minigpt4.models.minigpt_v2 import MiniGPTv2
        from minigpt4.processors.blip_processors import Blip2ImageEvalProcessor
        from minigpt4.conversation.conversation import CONV_VISION_minigptv2
        torch.manual_seed(0)
        model = MiniGPTv2(img_size=448, llama_model=str(a.llama_model.resolve()),
                          max_txt_len=500, end_sym='</s>', low_resource=False,
                          prompt_template='[INST] {} [/INST]', lora_r=64, lora_alpha=16)
        ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=False)['model']
        msg = model.load_state_dict(ckpt, strict=False)
        if msg.unexpected_keys or any(k in msg.missing_keys for k in ckpt):
            raise ValueError(f'Checkpoint loading mismatch: {msg}')
        print(f'Loaded stage3: {len(ckpt)} tensors; frozen base missing={len(msg.missing_keys)}', flush=True)
        del ckpt
        model = model.to(a.device).eval()
        processor = Blip2ImageEvalProcessor(image_size=448)
    metrics_path = a.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for dataset, split, records, full_n in plans:
        path = a.output / dataset / f'{split}_predictions.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {path}')
        c50 = c70 = invalid = 0
        iou_sum = 0.0
        for index, row in enumerate(rows):
            rec = records[index]
            if row.get('modality')!='T':raise ValueError('Nonthermal cache')
            if (row.get('index'), row.get('filename'), row.get('caption'), row.get('gt_xyxy')) != (index, rec[0], str(rec[3]), ground_truth(rec)):
                raise ValueError(f'Resume sample mismatch: {path}:{index}')
            pred = parse_box(row['response'], row['width'], row['height'])
            iou = box_iou_float32(pred, row['gt_xyxy']) if pred is not None else 0.0
            if pred != row['pred_xyxy'] or abs(iou - row['iou']) > 1e-5:
                raise ValueError(f'Resume prediction mismatch: {path}:{index}')
            c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None); iou_sum += iou
        n = len(rows)
        started = time.perf_counter()
        print(f'{dataset}/{split}: resuming {n}/{len(records)}', flush=True)
        with path.open('a', encoding='utf-8') as f:
            for index in range(n, len(records)):
                rec = records[index]
                image_path,pixels_sha=thermal_png(resolve_image(a.data_root,rec[0]))
                with Image.open(image_path) as im:
                    image = im.convert('RGB')
                width, height = image.size
                question = f'[refer] give me the location of {rec[3]}'
                conv = CONV_VISION_minigptv2.copy()
                conv.system = ''
                conv.append_message(conv.roles[0], f'<Img><ImageHere></Img> {question}')
                conv.append_message(conv.roles[1], None)
                with torch.inference_mode():
                    answer = model.generate(processor(image).unsqueeze(0).to(a.device),
                                            [conv.get_prompt()], max_new_tokens=20, do_sample=False, num_beams=1)[0]
                pred = parse_box(answer, width, height)
                gt = ground_truth(rec)
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                append_row(f, dict(index=index, filename=rec[0], caption=str(rec[3]),
                    width=width, height=height, modality='T',thermal_pixels_sha256=pixels_sha,prompt=conv.get_prompt(), response=answer,
                    pred_xyxy=pred, gt_xyxy=gt, iou=iou))
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None); iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n,
            complete=n == full_n, correct50=c50, correct70=c70, invalid=invalid,
            acc50=c50 / max(n, 1), acc70=c70 / max(n, 1), mean_iou=iou_sum / max(n, 1),
            prediction_file=str(path), annotation_sha256=annotations[f'{dataset}/{split}'])
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)

if __name__ == '__main__':
    main()
