#!/usr/bin/env python3
"""Thermal-only zero-shot grounding with the official VPP-LLaVA-13B checkpoint."""
import argparse
import os
import copy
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
from vpp_llava_thermal_pixels import resolve_image, thermal_png

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '2567a1dcd34350706cfe7102b56b6925f13ef8f4'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


PROMPT = ('Please provide the bounding box coordinate of the region this sentence describes: '
          '{expression}. Each image is accompanied by axes. If the question pertains to the '
          'bounding box coordinates, refer to the axes for the response.')


def decode_boxes(text, width, height):
    # Official eval_refcoco.py split parser and square-padding inverse.
    try:
        coords = [float(num) for num in text.strip('[]').split(', ')]
    except ValueError:
        return None, 'official_parser_failed'
    if len(coords) != 4 or not all(math.isfinite(v) for v in coords):
        return None, 'nonfinite_or_wrong_length'
    box = torch.tensor(coords, dtype=torch.float32)
    side = max(width, height)
    box *= side
    if height > width:
        box[0::2] -= (height-width)//2
        box = torch.nn.functional.relu(box)
    elif height < width:
        box[1::2] -= (width-height)//2
        box = torch.nn.functional.relu(box)
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, 'degenerate_box'
    return box.tolist(), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT / 'checkpoints/vpp-llava-13b')
    p.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    p.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--source-root', type=Path, default=ROOT/'vendor/VPP-LLaVA', help='Official source tree; may be a private relocated asset view')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.limit is not None and a.limit <= 0:
        p.error('--limit must be positive')
    for name in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.model', 'model.safetensors.index.json',
                 'integrity_verified.json'):
        if not (a.model / name).is_file():
            raise FileNotFoundError(a.model / name)
    integrity = json.loads((a.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'wayneicloud/VPP-LLaVA-13b' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official VPP-LLaVA-13B revision')
    shard_names = set(json.loads((a.model / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shard_names.issubset(integrity.get('sha256', {})):
        raise ValueError('Not all model weight shards have a verified SHA256')
    for name, expected in integrity['sha256'].items():
        if sha256(a.model/name) != expected:
            raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    print('Six official VPP-LLaVA weight shards and tokenizer SHA256 checks passed', flush=True)
    a.model = a.model.resolve()
    a.data_root = a.data_root.resolve()
    a.split_root = a.split_root.resolve()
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
    source = a.source_root.resolve()
    sys.path.insert(0, str(source))
    os.chdir(source)  # Official axis and DETR initialization use repository-relative paths.
    os.environ['EXTRA_VISION_TOWER_DELAY_LOAD'] = 'False'
    from transformers import AutoTokenizer
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    from llava.utils import disable_torch_init
    from llava.eval.refcoco_all.model_refcoco_loader import process_images

    settings = dict(model='wayneicloud/VPP-LLaVA-13b', revision=REVISION,
        checkpoint_integrity=integrity, input_modality='thermal',
        thermal_conversion='original uint8 first channel repeat3; lossless PNG; no external resize',
        thermal_converter_sha256=sha256(ROOT/'scripts/vpp_llava_thermal_pixels.py'),
        data_root=str(a.data_root), split_root=str(a.split_root),
        preprocessing='official CLIP mean square padding + CLIP336; official DETR long-side640 centered normalization/padding; original-size thermal repeat3 input',
        source_commit='facddebf24064de927eaef7409c28a5ba1f3cb21',
        dependency_sha256={
            'axis_initializer': sha256(source / 'llava/prompt_utils/aux_imgs/image_axis.pt'),
            'detr_initializer': sha256(ROOT / 'checkpoints/vpp-llava-deps/detr-r101-dc5-a2e86def.pth'),
            'clip_initializer': 'c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801',
        },
        prompt=PROMPT,
        output='official normalized xyxy list split parser; square-padding inverse and official lower-bound relu; no GT selection',
        precision='BF16', generation=dict(do_sample=False, use_cache=True, max_new_tokens=128, temperature=0, top_p=None, num_beams=1),
        attention='official builder default Transformers attention',
        invalid_policy='missing/malformed/nonfinite/degenerate box counts as miss; no GT correction',
        runtime_versions={n: importlib.metadata.version(n) for n in ('torch', 'torchvision', 'transformers', 'tokenizers', 'accelerate')},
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
    model = tokenizer = image_processor = extra_processor = None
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
            decoded, error = decode_boxes(row['response'], row['width'], row['height'])
            if pred != decoded or row.get('parse_error') != error:
                raise ValueError(f'Resume coordinate mismatch: {pred_path}:{i}')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou - row['iou']) > 1e-5:
                raise ValueError(f'Resume IoU mismatch: {pred_path}:{i}')
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
        if n < len(records) and model is None:
            disable_torch_init()  # Official evaluation avoids redundant random initialization.
            tokenizer = AutoTokenizer.from_pretrained(str(a.model), use_fast=False, local_files_only=True)
            model, loading = LlavaLlamaForCausalLM.from_pretrained(
                str(a.model), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                local_files_only=True, output_loading_info=True, device_map={'': a.device})
            atomic_json(a.output / 'loading_info.json', loading)
            if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                raise ValueError(loading)
            model.eval().to(device=a.device, dtype=torch.bfloat16)
            if len(tokenizer) != model.get_input_embeddings().num_embeddings:
                raise ValueError('Unexpected tokenizer embedding size')
            image_processor = model.get_vision_tower().image_processor
            extra_processor = model.get_extra_vision_tower().image_processor
            print('Strict checkpoint loading passed', flush=True)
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
                question = PROMPT.format(expression=phrase)
                marker = DEFAULT_IMAGE_TOKEN
                if model.config.mm_use_im_start_end:
                    marker = DEFAULT_IM_START_TOKEN + marker + DEFAULT_IM_END_TOKEN
                conv = conv_templates['vicuna_v1'].copy()
                conv.append_message(conv.roles[0], marker + '\n' + question)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()
                ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(a.device)
                pixels = process_images([image], image_processor, model.config).to(device=a.device, dtype=torch.bfloat16)
                extra = extra_processor.preprocess(copy.deepcopy(image), target={})
                extra_image = extra['image'].unsqueeze(0).to(device=a.device, dtype=torch.bfloat16)
                extra_mask = extra['mask'].unsqueeze(0).to(device=a.device)
                with torch.inference_mode():
                    output = model.generate_custom(
                        ids, images=pixels, image_sizes=[image.size], do_sample=False,
                        temperature=0, top_p=None, num_beams=1, max_new_tokens=128, use_cache=True,
                        extra_image=extra_image, extra_mask=extra_mask)
                response = tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
                pred, error = decode_boxes(response, w, h)
                gt = gt_box(rec)
                iou = box_iou_float32(pred, gt) if pred else 0.0
                append_row(out, dict(index=i, filename=rec[0], caption=str(rec[3]),
                    width=w, height=h, thermal_rgb_sha256=thermal_hash, clip_shape=list(pixels.shape), detr_shape=list(extra_image.shape), prompt=prompt, response=response,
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
