#!/usr/bin/env python3
"""UniVG-R1 thermal-only zero-shot evaluation following official LISA zero-shot inference."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from PIL import Image
from qwen_vl_utils import process_vision_info
from univgr1_protocol import build_prompt, parse_response
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
from univgr1_thermal_pixels_zenith import resolve_image, thermal_png
from rexseek_resume import read_rows, append_row, atomic_json
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = '8c137311d12e55ea1796df38a2d285a706b8d5ab'
CODE_REVISION = '44868ea30073c104d026186418291757454ae9d7'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x+w, y+h]


def inspect_saved(path, records, data_root):
    n = c50 = c70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        for row in read_rows(path, repair_tail=True):
            if n >= len(records):
                raise ValueError(f'Too many records: {path}')
            rec = records[n]
            expected = dict(index=n, filename=rec[0], caption=str(rec[3]),
                            input_phrase=str(rec[3]), gt_xyxy=gt_box(rec), modality='T',
                            thermal_pixels_sha256=thermal_png(resolve_image(data_root,rec[0]))[1])
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Annotation identity mismatch: {path}:{n}')
            pred = row['pred_xyxy']
            decoded = parse_response(row['response'], row['width'], row['height'])
            if pred != decoded['pred_xyxy'] or row['coordinate_indices'] != decoded['coordinate_indices']:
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
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/univg-r1')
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
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    protocol_path = args.output/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'GD-ML/UniVG-R1' or integrity.get('revision') != MODEL_REVISION:
        raise ValueError('Unexpected checkpoint repository/revision')
    expected = set(json.loads((args.checkpoint/'model.safetensors.index.json').read_text())['weight_map'].values())
    if not expected.issubset(integrity['sha256']):
        raise ValueError('Incomplete checkpoint SHA256 verification')
    for name in expected:
        if sha256(args.checkpoint/name) != integrity['sha256'][name]:
            raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    settings = dict(model='GD-ML/UniVG-R1', checkpoint_integrity=integrity,
        official_model_card_revision=MODEL_REVISION,
        official_code_revision=CODE_REVISION,
        official_zero_shot_source_sha256=sha256(ROOT/'vendor/UniVG-R1/eval/zero_shot/lisa_evaluation/eval.py'),
        evaluator_sha256=sha256(Path(__file__)),
        runtime_versions={n:importlib.metadata.version(n) for n in ('torch','transformers','qwen-vl-utils','flash-attn')},
        parser_sha256=sha256(ROOT/'scripts/univgr1_protocol.py'),
        processor_configuration_sha256={name:sha256(args.checkpoint/name) for name in
            ('config.json','preprocessor_config.json','tokenizer_config.json','added_tokens.json',
             'generation_config.json','chat_template.json')},
        rgb_only=False, modality='T: original uint8 first channel repeated3; no RGB input',
        thermal_adapter_sha256=sha256(ROOT/'scripts/univgr1_thermal_pixels_zenith.py'),
        thermal_loader_sha256=sha256(ROOT/'scripts/realvlgr1_thermal_pixels.py'),
        target_dataset_training=False, record_limit=args.limit,
        preprocessing='official single-image zero-shot LISA: AutoProcessor max_pixels=640000; process_vision_info; original-size thermal repeat3 lossless PNG, dynamic aspect ratio',
        precision='official BF16 + flash_attention_2; no quantization',
        prompt=build_prompt('{expression}'),
        generation=dict(max_new_tokens=256, other_parameters='checkpoint generation_config unchanged', seed=1234),
        parsing='official zero-shot: decode full generated sequence, first integer coordinate pair ((x1,y1),(x2,y2)); coordinates/1000 * original width,height; no GT selection',
        metric='float32 IoU >= 0.5/0.7; invalid/degenerate boxes are misses; inference errors abort')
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
                if not resolve_image(args.data_root,rec[0]).is_file():
                    raise FileNotFoundError(rec[0])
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
    import fcntl
    lock=(args.output/'.evaluation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol = dict(**settings, datasets=args.datasets, splits=args.splits,
        annotations=old.get('annotations', {}),
        versions={n:importlib.metadata.version(n) for n in
                  ('torch', 'torchvision', 'transformers', 'Pillow', 'huggingface-hub')})
    for p in plans:
        protocol['annotations'].setdefault(p['dataset'], {})[p['split']] = p['ann_hash']
    atomic_json(protocol_path, protocol)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = processor = None
    for p in plans:
        dataset, split, records = p['dataset'], p['split'], p['records']
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            if model is None:
                torch.manual_seed(1234)
                processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True, max_pixels=640000)
                model, loading_info = Qwen2VLForConditionalGeneration.from_pretrained(
                    args.checkpoint, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map=args.device,
                    local_files_only=True, output_loading_info=True)
                if any(loading_info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                    raise RuntimeError(f'Incomplete checkpoint loading: {loading_info}')
                atomic_json(args.output/'loading_info.json', json.loads(json.dumps(loading_info, default=list)))
                model.eval()
                if any(p.is_meta for p in model.parameters()):
                    raise RuntimeError('Checkpoint contains unresolved meta parameters')
                if processor.image_processor.max_pixels != 640000:
                    raise RuntimeError('Official zero-shot processor max_pixels was not applied')
                size = processor.image_processor.size
                atomic_json(args.output/'model_runtime.json', dict(
                    parameter_count=sum(v.numel() for v in model.parameters()),
                    weight_dtype=str(next(model.parameters()).dtype),
                    attention=model.config._attn_implementation,
                    processor_class=type(processor.image_processor).__name__, processor_size=dict(size),
                    max_pixels=processor.image_processor.max_pixels,
                    generation_config=model.generation_config.to_dict(),
                    unresolved_meta_parameters=sum(int(p.is_meta) for p in model.parameters())))
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image, thermal_digest = thermal_png(resolve_image(args.data_root,rec[0]))
                    with Image.open(image) as source:
                        rgb = source.convert('RGB')
                    width, height = rgb.size
                    messages = [dict(role='user', content=[dict(type='image', image=str(image)),
                        dict(type='text', text=build_prompt(str(rec[3])))])]
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    image_inputs, _ = process_vision_info(messages)
                    inputs = processor(text=[prompt], images=image_inputs, padding=True, return_tensors='pt').to(model.device)
                    if not (args.output/'first_input_geometry.json').exists():
                        atomic_json(args.output/'first_input_geometry.json', dict(
                            original_size=[width,height], image_grid_thw=inputs['image_grid_thw'].cpu().tolist(),
                            patch_size=processor.image_processor.patch_size,
                            input_ids_shape=list(inputs.input_ids.shape)))
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=256)
                    response_ids = generated
                    response = processor.batch_decode(response_ids, skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False)[0]
                    result = parse_response(response, width, height)
                    pred, gt = result['pred_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    invalid += int(pred is None)
                    append_row(stream,dict(index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]), modality='T', thermal_pixels_sha256=thermal_digest, width=width, height=height,
                        gt_xyxy=gt, iou=iou, response=response,
                        response_token_ids=response_ids[0].cpu().tolist(),
                        completion=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0], **result))
                    stream.flush()
                    if n % 20 == 0 or n == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} '
                              f'Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            p['partial'].replace(p['final'])
        prior = metrics.get(dataset, {}).get(split, {})
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=p['full_n'], correct50=c50,
            correct70=c70, invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1),
            mean_iou=iou_sum/max(n,1), complete=n==p['full_n'], seconds=prior.get('seconds',0)+time.perf_counter()-started,
            seconds_excludes_prior_partial=bool(saved and not prior), resumed_records=saved,
            annotation_sha256=p['ann_hash'], prediction_file=str(p['final']))
        atomic_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
