#!/usr/bin/env python3
"""Thermal zero-shot REC evaluation using the official Shikra 7B model."""
import argparse
import fcntl
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vendor/Shikra'))
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
from shikra_thermal_pixels_zenith import thermal_png, resolve_image
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
SOURCE_COMMIT = 'ff79a4ced85d21739e1a4c5cec9e1e8f896b962c'
DELTA_REVISION = '3f9519647a3ce92099a201741a9a63e0e9b9b4cf'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def decode_box(answer, width, height, formatter):
    groups = formatter.extract(answer)
    if len(groups) != 1 or len(groups[0]) != 1:
        return None, 'missing_or_multiple_boxes'
    coords = groups[0][0]
    if len(coords) != 4 or not all(math.isfinite(x) for x in coords):
        return None, 'malformed_box'
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None, 'out_of_range_or_degenerate_box'

    side = max(width, height)
    px1, py1, px2, py2 = (x1*side, y1*side, x2*side, y2*side)
    if width > height:
        offset = (width-height)//2
        py1 -= offset
        py2 -= offset
    elif height > width:
        offset = (height-width)//2
        px1 -= offset
        px2 -= offset
    box = [max(0., min(float(width), px1)), max(0., min(float(height), py1)),
           max(0., min(float(width), px2)), max(0., min(float(height), py2))]
    if box[0] >= box[2] or box[1] >= box[3]:
        return None, 'box_outside_original_image'
    return box, None


def make_model(model_path, clip_path, device):
    from mmengine import Config
    from mllm.dataset.process_function import PlainBoxFormatter
    from mllm.models.builder.build_shikra import load_pretrained_shikra

    model_args = Config(dict(
        type='shikra', version='v1', cache_dir=None,
        model_name_or_path=str(model_path), vision_tower=str(clip_path),
        pretrain_mm_mlp_adapter=None, mm_vision_select_layer=-2,
        model_max_length=2048, freeze_backbone=False,
        tune_mm_mlp_adapter=False, freeze_mm_mlp_adapter=False,
        is_multimodal=True, sep_image_conv_front=False, image_token_len=256,
        mm_use_im_start_end=True,
        target_processor=dict(boxes=dict(type='PlainBoxFormatter')),
        process_func_args=dict(
            conv=dict(type='ShikraConvProcess'),
            target=dict(type='BoxFormatProcess'),
            text=dict(type='ShikraTextProcess'),
            image=dict(type='ShikraImageProcessor')),
        conv_args=dict(conv_template='vicuna_v1.1',
                       transforms=dict(type='Expand2square'),
                       tokenize_kwargs=dict(truncation_size=None)),
        gen_kwargs_set_pad_token_id=True, gen_kwargs_set_bos_token_id=True,
        gen_kwargs_set_eos_token_id=True))
    training_args = Config(dict(bf16=False, fp16=True, device=device, fsdp=None))
    model, preprocessor = load_pretrained_shikra(model_args, training_args,
                                               torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model.to(dtype=torch.float16, device=device).eval()
    model.model.vision_tower[0].to(dtype=torch.float16, device=device)
    preprocessor['target'] = {'boxes': PlainBoxFormatter()}
    return model, preprocessor, PlainBoxFormatter()


def infer(model, preprocessor, formatter, image_path, phrase, device):
    from mllm.dataset.builder import prepare_interactive
    from mllm.dataset.utils.transform import expand2square

    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    square = expand2square(image)
    ds = prepare_interactive(model.model_args if hasattr(model, 'model_args') else _MODEL_ARGS,
                             preprocessor)
    ds.set_image(square)
    prompt = f'Can you point out {phrase} in the image <image> and provide the coordinates of its location?'
    ds.append_message(role=ds.roles[0], message=prompt)
    inputs = ds.to_model_input()
    inputs['images'] = inputs['images'].to(device=device, dtype=torch.float16)
    inputs['input_ids'] = inputs['input_ids'].to(device)
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16):
        output = model.generate(**inputs, use_cache=True, do_sample=False,
            pad_token_id=preprocessor['text'].pad_token_id,
            bos_token_id=preprocessor['text'].bos_token_id,
            eos_token_id=preprocessor['text'].eos_token_id,
            max_new_tokens=1024, num_beams=1)
    answer = preprocessor['text'].batch_decode(
        output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
    box, error = decode_box(answer, width, height, formatter)
    return dict(width=width, height=height, prompt=prompt, response=answer,
                pred_xyxy=box, parse_error=error)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'checkpoints/shikra-7b')
    p.add_argument('--clip', type=Path, default=ROOT/'checkpoints/clip-vit-large-patch14')
    p.add_argument('--data-root', type=Path, default=DATA/'image_data')
    p.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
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
    commit = subprocess.check_output(['git', '-C', str(ROOT/'vendor/Shikra'),
                                      'rev-parse', 'HEAD'], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f'Unexpected official Shikra source commit: {commit}')

    plans, annotations = [], {}
    for ds in a.datasets:
        for sp in a.splits:
            ann = split_path(a.split_root, ds, sp)
            records = torch.load(ann, map_location='cpu', weights_only=False)
            total = len(records)
            if a.limit:
                records = records[:a.limit]
            for rec in records:
                image = resolve_image(a.data_root, rec[0])
                if not image.is_file():
                    raise FileNotFoundError(image)
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression: {ann}')
            annotations[f'{ds}/{sp}'] = sha256(ann)
            plans.append((ds, sp, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records', flush=True)
    if a.check_only:
        return
    for path in (a.model/'config.json', a.model/'integrity_verified.json',
                 a.clip/'config.json', a.clip/'pytorch_model.bin',
                 a.clip/'integrity_verified.json'):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (a.model/'integrity_verified.json').is_file():
        raise FileNotFoundError('Run scripts/setup_shikra.sh after providing the licensed LLaMA-1 base')

    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):
        raise ValueError('RGB output protected')
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(f'Output exists: {a.output}; use --resume')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(model='Shikra-7B', source_commit=SOURCE_COMMIT,
        delta_revision=DELTA_REVISION,
        delta_integrity=json.loads((ROOT/'checkpoints/shikra-7b-delta-v1/integrity_verified.json').read_text()),
        merged_checkpoint_sha256=sha256(a.model/'integrity_verified.json'),
        vision_tower='openai/clip-vit-large-patch14; pinned local official weights',
        preprocessing='original uint8 thermal first channel repeated3; lossless original-size PNG; official Shikra CLIP processor, Expand2square white canvas',
        modality='T', thermal_helper_sha256=sha256(ROOT/'scripts/shikra_thermal_pixels_zenith.py'),
        rgb_evaluator_sha256=sha256(ROOT/'scripts/evaluate_shikra.py'),
        precision='official FP16',
        prompt='Can you point out {expression} in the image <image> and provide the coordinates of its location?',
        generation=dict(do_sample=False, max_new_tokens=1024, num_beams=1, use_cache=True),
        box_format='official normalized 0..1 square-canvas coordinate lists; inverse Expand2square to original RGB dimensions',
        invalid_policy='zero boxes, multiple boxes, malformed or out-of-range boxes count as misses; no GT selection',
        annotations=annotations, limit=a.limit,
        runtime_versions={n: __import__(n).__version__ for n in ('torch', 'transformers')},
        evaluator_sha256=sha256(Path(__file__).resolve()), iou='float32 continuous xyxy; >=0.5 and >=0.7')
    protocol = a.output/'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        for key, value in manifest.items():
            if old.get(key) != value:
                raise ValueError(f'Protocol mismatch: {key}')
    else:
        atomic_json(protocol, manifest)

    global _MODEL_ARGS
    model = preprocessor = formatter = None
    _MODEL_ARGS = _model_args_for_interactive()
    metrics_path = a.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for ds, sp, records, total in plans:
        pred_path = a.output/ds/f'{sp}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(pred_path, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {pred_path}')
        n = c50 = c70 = invalid = 0
        iou_sum = 0.
        for i, row in enumerate(rows):
            rec = records[i]
            if row.get('modality') != 'T' or 'thermal_pixels_sha256' not in row:
                raise ValueError('Non-thermal cached row')
            gt = gt_box(rec)
            if (row.get('index'), row.get('filename'), row.get('caption'), row.get('gt_xyxy')) != (i, rec[0], str(rec[3]), gt):
                raise ValueError(f'Resume sample mismatch: {pred_path}:{i}')
            iou = box_iou_float32(row.get('pred_xyxy'), gt) if row.get('pred_xyxy') else 0.
            if abs(iou-row.get('iou', -1)) > 1e-5:
                raise ValueError(f'Resume IoU mismatch: {pred_path}:{i}')
            n += 1; c50 += iou >= .5; c70 += iou >= .7
            invalid += row.get('pred_xyxy') is None; iou_sum += iou
        print(f'{ds}/{sp}: resuming {n}/{len(records)}', flush=True)
        started = time.perf_counter()
        if n < len(records) and model is None:
            for asset in (a.model, a.clip):
                for name, digest in json.loads((asset/'integrity_verified.json').read_text())['sha256'].items():
                    if sha256(asset/name) != digest:
                        raise ValueError(f'Checkpoint SHA mismatch: {asset/name}')
            model, preprocessor, formatter = make_model(a.model, a.clip, a.device)
        with pred_path.open('a', encoding='utf-8') as stream:
            for i in range(n, len(records)):
                rec = records[i]
                image, pixel_sha = thermal_png(resolve_image(a.data_root, rec[0]))
                result = infer(model, preprocessor, formatter, image, ' '.join(str(rec[3]).split()), a.device)
                gt = gt_box(rec)
                iou = box_iou_float32(result['pred_xyxy'], gt) if result['pred_xyxy'] else 0.
                append_row(stream, dict(index=i, filename=rec[0], caption=str(rec[3]), **result,
                                        gt_xyxy=gt, iou=iou, modality='T', thermal_pixels_sha256=pixel_sha))
                n += 1; c50 += iou >= .5; c70 += iou >= .7
                invalid += result['pred_xyxy'] is None; iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(ds, {})[sp] = dict(n=n, full_split_n=total, complete=n == total,
            correct50=c50, correct70=c70, invalid=invalid, acc50=c50/max(n, 1),
            acc70=c70/max(n, 1), mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path),
            annotation_sha256=annotations[f'{ds}/{sp}'])
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def _model_args_for_interactive():
    from mmengine import Config
    return Config(dict(
        type='shikra', version='v1', model_name_or_path='', vision_tower='',
        mm_vision_select_layer=-2, image_token_len=256, mm_use_im_start_end=True,
        sep_image_conv_front=False,
        process_func_args=dict(conv=dict(type='ShikraConvProcess'),
            target=dict(type='BoxFormatProcess'), text=dict(type='ShikraTextProcess'),
            image=dict(type='ShikraImageProcessor')),
        conv_args=dict(conv_template='vicuna_v1.1',
            transforms=dict(type='Expand2square'), tokenize_kwargs=dict(truncation_size=None))))


if __name__ == '__main__':
    main()
