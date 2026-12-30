#!/usr/bin/env python3
"""Griffon-G thermal-only zero-shot evaluation following official eval_rec.py."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import torch
import numpy as np
from rexseek_resume import read_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
sys.path.insert(0, str(ROOT/'vendor/Griffon'))
from griffon.model.builder import load_pretrained_model
from griffon.conversation import conv_templates, SeparatorStyle
from griffon.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from griffon.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria
from torchvision import transforms
from PIL import Image
from griffong_protocol import build_prompt, parse_response
from verify_mllm_zero_shot import box_iou_float32

HOME = Path(os.environ.get("ZENITH_HOME", str(ROOT.parents[1])))
DATA = HOME/"RGBTGrounding/dataset_and_pretrain_model/datasets/VG"
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = '4fc24e02543630cf275452657fef9d5efb1a49ed'
CODE_REVISION = 'f1b31751a40b65f34b858a26c7eed77bd71f76c5'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, obj):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def thermal_path(root, name):
    p=root/'rgbtvg/rgbtvg-images/all/ir'/name
    if p.is_file(): return p
    if p.is_symlink():
        target=os.readlink(p)
        if target.startswith('../../'):
            moved=HOME/target[len('../../'):]
            if moved.is_file(): return moved
    raise FileNotFoundError(p)


def thermal_pixels(path):
    with Image.open(path) as im:
        mode=im.mode
        if mode not in ('L','RGB','RGBA'): raise ValueError(f'Unsupported thermal mode: {mode}')
        x=np.asarray(im)
    x=x[...,0] if x.ndim==3 else x
    if x.ndim!=2 or x.dtype!=np.uint8: raise ValueError('Expected stored uint8 thermal channel')
    return np.ascontiguousarray(np.repeat(x[...,None],3,axis=2)), mode


def inspect_saved(path, records, data_root):
    n = c50 = c70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        if True:
            for row in read_rows(path, repair_tail=True):
                if n >= len(records):
                    raise ValueError(f'Too many records: {path}')
                rec = records[n]
                expected = dict(index=n, filename=rec[0], caption=str(rec[3]),
                                input_phrase=str(rec[3]), gt_xyxy=gt_box(rec))
                if any(row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f'Annotation identity mismatch: {path}:{n}')
                pixels, mode = thermal_pixels(thermal_path(data_root, rec[0]))
                if row.get('modality') != 'T' or row.get('thermal_pixel_sha256') != hashlib.sha256(pixels.tobytes()).hexdigest() or [row['width'],row['height']] != [pixels.shape[1],pixels.shape[0]]:
                    raise ValueError(f'Thermal input mismatch: {path}:{n}')
                pred = row['pred_xyxy']
                decoded = parse_response(row['response'], row['width'], row['height'])
                if pred != decoded['pred_xyxy'] or row['normalized_box'] != decoded['normalized_box']:
                    raise ValueError(f'Coordinate mapping mismatch: {path}:{n}')
                iou = box_iou_float32(pred, row['gt_xyxy']) if pred is not None else 0.0
                invalid += int(pred is None)
                if abs(iou-row['iou']) > 1e-5:
                    raise ValueError(f'IoU mismatch: {path}:{n}')
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                iou_sum += iou
    return n, c50, c70, invalid, iou_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/griffon-g-gemma2-27B')
    parser.add_argument('--data-root', type=Path, default=DATA/'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT/"runs/custom_official_rgb").resolve()): parser.error("Historical RGB output protected")
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    protocol_path = args.output/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'JefferyZhan/Griffon-G-gemma2-27B' or integrity.get('revision') != MODEL_REVISION:
        raise ValueError('Unexpected checkpoint repository/revision')
    expected = set(json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(integrity['sha256']):
        raise ValueError('Incomplete checkpoint SHA256 verification')
    settings = dict(model='JefferyZhan/Griffon-G-gemma2-27B', checkpoint_integrity=integrity,
        official_code_revision=CODE_REVISION,
        source_sha256={str(p.relative_to(ROOT/'vendor/Griffon')):sha256(p)
            for p in sorted((ROOT/'vendor/Griffon/griffon').rglob('*.py'))},
        parser_sha256=sha256(ROOT/'scripts/griffong_protocol.py'),
        checkpoint_configuration_sha256={name:sha256(args.checkpoint/name) for name in
            ('config.json','generation_config.json','tokenizer_config.json')},
        runtime_versions={n:importlib.metadata.version(n) for n in
            ('torch','torchvision','transformers','accelerate','flash-attn','sentencepiece')},
        vision_integrity={name:json.loads((ROOT/'checkpoints'/name/'integrity_verified.json').read_text())
            for name in ('griffon-clip-1022','clip-vit-large-patch14')},
        rgb_only=False, modality="T", thermal_representation="stored uint8 first channel repeat3, unchanged original dimensions", evaluator_sha256=sha256(Path(__file__)), target_dataset_training=False, record_limit=args.limit,
        preprocessing='official REC: Resize square1022 then CLIP preprocess; no visual prompt input',
        precision='official REC: BF16 model; vision tower cast FP16 by official builder; image tensors half then BF16',
        prompt='Can you point out {expression} in the image and provide the coordinates of its location?',
        conversation='official gemma_instruct with image token and KeywordsStoppingCriteria',
        generation=dict(num_beams=1,max_new_tokens=128,use_cache=True,return_dict_in_generate=True,output_scores=True),
        parsing='official extract regex (4 coordinates with 3 decimal places); first accepted box; original width/height scaling; no GT selection',
        metric='float32 IoU >= 0.5/0.7; invalid boxes are misses; inference errors abort')
    if nonempty:
        for k, v in settings.items():
            if old.get(k) != v:
                raise ValueError(f'Incompatible resume protocol: {k}')
    plans = []
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            ann_hash = sha256(ann)
            previous = old.get('annotations', {}).get(dataset, {}).get(split)
            if previous and previous != ann_hash:
                raise ValueError(f'Annotation changed: {ann}')
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for rec in records:
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression in {ann}')
                thermal_path(args.data_root, rec[0])
            final = args.output/dataset/f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both partial and final files exist: {final}')
            stats = inspect_saved(final if final.exists() else partial, records, args.data_root)
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final file: {final}')
            plans.append(dict(dataset=dataset, split=split, records=records, full_n=full_n,
                              ann_hash=ann_hash, final=final, partial=partial, stats=stats))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p["records"]) for p in plans)} records', flush=True)
    if args.check_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(**settings, datasets=args.datasets, splits=args.splits,
        annotations=old.get('annotations', {}),
        versions={n:importlib.metadata.version(n) for n in
                  ('torch', 'torchvision', 'transformers', 'Pillow', 'huggingface-hub')})
    for p in plans:
        protocol['annotations'].setdefault(p['dataset'], {})[p['split']] = p['ann_hash']
    atomic_json(protocol_path, protocol)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = tokenizer = image_processor = None
    for p in plans:
        dataset, split, records = p['dataset'], p['split'], p['records']
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            if model is None:
                tokenizer, model, image_processor, _ = load_pretrained_model(
                    str(args.checkpoint),None,'Griffon-G-gemma2-27B',torch_dtype=torch.bfloat16,
                    device_map=args.device, device='cuda')
                model.eval()
                unresolved = [name for name, value in model.named_parameters() if value.is_meta]
                if unresolved:
                    raise RuntimeError(f'Unloaded checkpoint parameters: {unresolved[:20]}')
                resize=transforms.Resize((image_processor.size['shortest_edge'],)*2)
                conv=conv_templates['gemma_instruct'].copy()
                stop_str=conv.sep if conv.sep_style!=SeparatorStyle.TWO else conv.sep2
                atomic_json(args.output/'model_runtime.json', dict(
                    parameter_count=sum(v.numel() for v in model.parameters()),
                    unresolved_meta_parameters=len(unresolved),
                    weight_dtype=str(next(model.parameters()).dtype),
                    attention=model.config._attn_implementation,
                    processor_size=image_processor.size,
                    vision_dtype=str(model.get_vision_tower().dtype)))
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image = thermal_path(args.data_root, rec[0])
                    pixels, thermal_mode = thermal_pixels(image)
                    rgb = Image.fromarray(pixels)
                    width, height = rgb.size
                    image_tensor=image_processor.preprocess(resize(rgb),return_tensors='pt')['pixel_values']
                    query=build_prompt(str(rec[3]))
                    if model.config.mm_use_im_start_end:
                        query=DEFAULT_IM_START_TOKEN+DEFAULT_IMAGE_TOKEN+DEFAULT_IM_END_TOKEN+'\n'+query
                    else:query=DEFAULT_IMAGE_TOKEN+'\n'+query
                    conv=conv_templates['gemma_instruct'].copy()
                    conv.append_message(conv.roles[0],query)
                    conv.append_message(conv.roles[1],None)
                    prompt=conv.get_prompt()
                    input_ids=tokenizer_image_token(prompt,tokenizer,IMAGE_TOKEN_INDEX,
                        return_tensors='pt').unsqueeze(0).to(args.device)
                    if not (args.output/'first_input_geometry.json').exists():
                        atomic_json(args.output/'first_input_geometry.json',dict(original_size=[width,height],
                            image_tensor_shape=list(image_tensor.shape),input_ids_shape=list(input_ids.shape)))
                    image_tensor=image_tensor.half().to(args.device)
                    stopping=KeywordsStoppingCriteria([stop_str],tokenizer,input_ids)
                    with torch.inference_mode():
                        generated=model.generate(input_ids,images=image_tensor.to(dtype=torch.bfloat16,
                            device=args.device,non_blocking=True),num_beams=1,max_new_tokens=128,
                            use_cache=True,stopping_criteria=[stopping],return_dict_in_generate=True,output_scores=True)
                    response_ids=generated.sequences
                    response=tokenizer.batch_decode(response_ids,skip_special_tokens=True)[0].strip()
                    result = parse_response(response, width, height)
                    pred, gt = result['pred_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    invalid += int(pred is None)
                    stream.write(json.dumps(dict(index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]), width=width, height=height, modality="T",
                        thermal_path=str(image), thermal_mode=thermal_mode,
                        thermal_pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                        gt_xyxy=gt, iou=iou, response=response,
                        response_token_ids=response_ids[0].cpu().tolist(), **result), ensure_ascii=False)+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                    if n % 20 == 0 or n == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            p['partial'].replace(p['final'])
        prior = metrics.get(dataset, {}).get(split, {})
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=p['full_n'], correct50=c50,
            correct70=c70, invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1), seconds=prior.get('seconds',0)+time.perf_counter()-started,
            seconds_excludes_prior_partial=bool(saved and not prior), resumed_records=saved,
            annotation_sha256=p['ann_hash'], prediction_file=str(p['final']))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
