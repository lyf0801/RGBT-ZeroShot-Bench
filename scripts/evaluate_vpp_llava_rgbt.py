#!/usr/bin/env python3
"""RGB-T zero-shot grounding with the official VPP-LLaVA-13B checkpoint."""
import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from vpp_llava_thermal_pixels import resolve_image, thermal_png

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '2567a1dcd34350706cfe7102b56b6925f13ef8f4'
PROMPT = ('Please provide the bounding box coordinate of the region this sentence describes: '
          '{expression}. Each image is accompanied by axes. If the question pertains to the '
          'bounding box coordinates, refer to the axes for the response.')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_rgb(root, filename):
    source = Path(root) / 'rgbtvg/rgbtvg-images/all/rgb' / filename
    if source.is_file():
        return source
    if source.is_symlink():
        target = os.readlink(source)
        if target.startswith('../../'):
            relocated = ROOT.parents[1] / target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(source)


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def decode_boxes(text, width, height):
    try:
        coords = [float(value) for value in text.strip('[]').split(', ')]
    except ValueError:
        return None, 'official_parser_failed'
    if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
        return None, 'nonfinite_or_wrong_length'
    box = torch.tensor(coords, dtype=torch.float32)
    side = max(width, height)
    box *= side
    if height > width:
        box[0::2] -= (height - width) // 2
        box = torch.nn.functional.relu(box)
    elif height < width:
        box[1::2] -= (width - height) // 2
        box = torch.nn.functional.relu(box)
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, 'degenerate_box'
    return box.tolist(), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'checkpoints/vpp-llava-13b')
    parser.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if not torch.cuda.is_available() and not args.check_only:
        raise RuntimeError('CUDA is required for VPP-LLaVA inference')

    model_dir = args.model
    for name in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.model',
                 'model.safetensors.index.json', 'integrity_verified.json'):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    integrity = json.loads((model_dir / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'wayneicloud/VPP-LLaVA-13b' or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint is not the pinned official VPP-LLaVA-13B revision')
    shard_names = set(json.loads((model_dir / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shard_names.issubset(integrity.get('sha256', {})):
        raise ValueError('Not all VPP-LLaVA weight shards have verified SHA256 entries')
    for name, expected in integrity['sha256'].items():
        if sha256(model_dir / name) != expected:
            raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    print('Six official VPP-LLaVA weight shards and tokenizer SHA256 checks passed', flush=True)

    args.model = args.model.resolve()
    args.data_root = args.data_root.resolve()
    args.split_root = args.split_root.resolve()
    plans, annotation_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            total = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                if not str(record[3]).strip():
                    raise ValueError(f'Empty expression in {annotation}')
                rgb_path = resolve_rgb(args.data_root, record[0])
                thermal_path = resolve_image(args.data_root, record[0])
                with Image.open(rgb_path) as rgb_file, Image.open(thermal_path) as thermal_file:
                    if rgb_file.size != thermal_file.size:
                        raise ValueError(f'RGB/T image sizes differ: {record[0]}')
            annotation_hashes[f'{dataset}/{split}'] = sha256(annotation)
            plans.append((dataset, split, records, total))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions', flush=True)
    if args.check_only:
        return

    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    source = (ROOT / 'vendor/VPP-LLaVA').resolve()
    sys.path.insert(0, str(source))
    os.chdir(source)
    os.environ['EXTRA_VISION_TOWER_DELAY_LOAD'] = 'False'
    from transformers import AutoTokenizer
    from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    from llava.utils import disable_torch_init
    from llava.eval.refcoco_all.model_refcoco_loader import process_images
    from vpp_llava_rgbt_runtime import FusionAdapter

    settings = dict(
        model='wayneicloud/VPP-LLaVA-13b', revision=REVISION, checkpoint_integrity=integrity,
        input_modality='RGB-T',
        fusion='same frozen VPP weights encode RGB and original uint8 thermal channel0 repeated to 3 channels; raw elementwise feature sum before each native projector',
        fusion_points={'CLIP': 'native visual tower outputs summed before unchanged mm_projector',
                       'DETR': 'complete native query features summed before unchanged grd_projector'},
        thermal_conversion='original uint8 channel0 repeated to three channels; lossless PNG; no external resize',
        preprocessing='official CLIP square padding at 336 plus official DETR centered normalization/padding at 640, independently for RGB and repeated-channel T',
        source_commit='facddebf24064de927eaef7409c28a5ba1f3cb21',
        dependency_sha256={'axis_initializer': sha256(source / 'llava/prompt_utils/aux_imgs/image_axis.pt'),
                           'detr_initializer': sha256(ROOT / 'checkpoints/vpp-llava-deps/detr-r101-dc5-a2e86def.pth'),
                           'clip_initializer': 'c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801'},
        prompt=PROMPT, conversation='official vicuna_v1 conversation template with original VPP REC user request',
        output='official normalized xyxy parser and square-padding inverse; one parsed box; no GT selection',
        precision='BF16', generation=dict(do_sample=False, use_cache=True, max_new_tokens=128,
                                          temperature=0, top_p=None, num_beams=1),
        runtime_versions={name: importlib.metadata.version(name) for name in
                          ('torch', 'torchvision', 'transformers', 'tokenizers', 'accelerate')},
        evaluator_sha256=sha256(Path(__file__).resolve()),
        runtime_sha256=sha256(Path(__file__).with_name('vpp_llava_rgbt_runtime.py')),
        annotations=annotation_hashes, limit=args.limit,
        iou='float32 continuous xyxy; Acc@0.5 and Acc@0.7')
    protocol = args.output / 'protocol.json'
    if protocol.exists():
        old = json.loads(protocol.read_text())
        changed = [key for key, value in settings.items() if old.get(key) != value]
        if changed:
            raise ValueError(f'Protocol mismatch: {changed}')
    else:
        atomic_json(protocol, settings)

    model = tokenizer = image_processor = extra_processor = fusion = None
    metrics_path = args.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for dataset, split, records, full_count in plans:
        prediction_file = args.output / dataset / f'{split}_predictions.jsonl'
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(prediction_file, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {prediction_file}')
        correct50 = correct70 = invalid = 0
        iou_sum = 0.0
        for index, row in enumerate(rows):
            record = records[index]
            gt = gt_box(record)
            if (row.get('index') != index or row.get('filename') != record[0]
                    or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt):
                raise ValueError(f'Resume sample mismatch: {prediction_file}:{index}')
            prediction, error = decode_boxes(row['response'], row['width'], row['height'])
            if row.get('pred_xyxy') != prediction or row.get('parse_error') != error:
                raise ValueError(f'Resume parser mismatch: {prediction_file}:{index}')
            iou = box_iou_float32(prediction, gt) if prediction else 0.0
            if not math.isclose(iou, row.get('iou', -1), abs_tol=1e-5):
                raise ValueError(f'Resume IoU mismatch: {prediction_file}:{index}')
            correct50 += int(iou >= .5)
            correct70 += int(iou >= .7)
            invalid += int(prediction is None)
            iou_sum += iou

        print(f'{dataset}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
        if len(rows) < len(records) and model is None:
            disable_torch_init()
            tokenizer = AutoTokenizer.from_pretrained(str(args.model), use_fast=False, local_files_only=True)
            model, loading = LlavaLlamaForCausalLM.from_pretrained(
                str(args.model), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                local_files_only=True, output_loading_info=True, device_map={'': args.device})
            atomic_json(args.output / 'loading_info.json', loading)
            if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError(loading)
            model.eval().requires_grad_(False).to(device=args.device, dtype=torch.bfloat16)
            if len(tokenizer) != model.get_input_embeddings().num_embeddings:
                raise ValueError('Unexpected tokenizer embedding size')
            image_processor = model.get_vision_tower().image_processor
            extra_processor = model.get_extra_vision_tower().image_processor
            fusion = FusionAdapter(model)
            print('Strict VPP checkpoint loading passed; CLIP and DETR fusion hooks installed', flush=True)

        started = time.perf_counter()
        with prediction_file.open('a', encoding='utf-8') as output:
            for index in range(len(rows), len(records)):
                record = records[index]
                rgb_path = resolve_rgb(args.data_root, record[0])
                thermal_source = resolve_image(args.data_root, record[0])
                thermal_path, thermal_hash = thermal_png(thermal_source)
                with Image.open(rgb_path) as image_file:
                    rgb_image = image_file.convert('RGB')
                with Image.open(thermal_path) as image_file:
                    thermal_image = image_file.convert('RGB')
                if rgb_image.size != thermal_image.size:
                    raise ValueError(f'RGB/T image sizes differ: {record[0]}')
                width, height = rgb_image.size

                question = PROMPT.format(expression=str(record[3]))
                marker = DEFAULT_IMAGE_TOKEN
                if model.config.mm_use_im_start_end:
                    marker = DEFAULT_IM_START_TOKEN + marker + DEFAULT_IM_END_TOKEN
                conversation = conv_templates['vicuna_v1'].copy()
                conversation.append_message(conversation.roles[0], marker + '\n' + question)
                conversation.append_message(conversation.roles[1], None)
                prompt = conversation.get_prompt()
                input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX,
                                                  return_tensors='pt').unsqueeze(0).to(args.device)

                rgb_pixels = process_images([rgb_image], image_processor, model.config).to(
                    device=args.device, dtype=torch.bfloat16)
                thermal_pixels = process_images([thermal_image], image_processor, model.config).to(
                    device=args.device, dtype=torch.bfloat16)
                rgb_extra = extra_processor.preprocess(copy.deepcopy(rgb_image), target={})
                thermal_extra = extra_processor.preprocess(copy.deepcopy(thermal_image), target={})
                rgb_extra_image = rgb_extra['image'].unsqueeze(0).to(device=args.device, dtype=torch.bfloat16)
                rgb_extra_mask = rgb_extra['mask'].unsqueeze(0).to(device=args.device)
                thermal_extra_image = thermal_extra['image'].unsqueeze(0).to(device=args.device, dtype=torch.bfloat16)
                thermal_extra_mask = thermal_extra['mask'].unsqueeze(0).to(device=args.device)
                fusion.set_thermal(thermal_pixels, thermal_extra_image, thermal_extra_mask)

                with torch.inference_mode():
                    output_ids = model.generate_custom(
                        input_ids, images=rgb_pixels, image_sizes=[rgb_image.size],
                        do_sample=False, temperature=0, top_p=None, num_beams=1,
                        max_new_tokens=128, use_cache=True,
                        extra_image=rgb_extra_image, extra_mask=rgb_extra_mask)
                response = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
                prediction, error = decode_boxes(response, width, height)
                gt = gt_box(record)
                iou = box_iou_float32(prediction, gt) if prediction else 0.0
                append_row(output, dict(index=index, filename=record[0], caption=str(record[3]),
                    width=width, height=height, thermal_rgb_sha256=thermal_hash,
                    prompt=prompt, response=response, pred_xyxy=prediction, parse_error=error,
                    gt_xyxy=gt, iou=iou, modality='RGB-T', fusion_audit=fusion.audit()))
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(prediction is None)
                iou_sum += iou
                done = index + 1
                if done % 20 == 0 or done == len(records):
                    print(f'{dataset}/{split} {done}/{len(records)} Acc50={100*correct50/done:.2f} '
                          f'Acc70={100*correct70/done:.2f} invalid={invalid} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)

        count = len(records)
        metrics.setdefault(dataset, {})[split] = dict(
            n=count, full_split_n=full_count, complete=count == full_count,
            correct50=correct50, correct70=correct70, invalid=invalid,
            acc50=correct50/max(count, 1), acc70=correct70/max(count, 1),
            mean_iou=iou_sum/max(count, 1), prediction_file=str(prediction_file))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
