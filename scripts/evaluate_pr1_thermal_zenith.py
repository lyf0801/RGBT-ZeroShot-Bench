#!/usr/bin/env python3
"""PR1 thermal-only zero-shot evaluation following official vLLM grounding evaluation."""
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
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from PIL import Image
from qwen_vl_utils import process_vision_info
from pr1_protocol import build_prompt, parse_response
from pr1_thermal_pixels_zenith import resolve_image,thermal_png
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = '5188f825279a9c11a212678f35baf12631b55070'
CODE_REVISION = 'e0b4b2cdb4e2207beb8945bff60c8917a4d6dc38'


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


def inspect_saved(path, records):
    n = c50 = c70 = invalid = 0
    iou_sum = 0.0
    if path.exists():
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            tail=raw.rsplit(b'\n',1)[-1]
            try:json.loads(tail)
            except json.JSONDecodeError:
                with path.open('r+b') as f:f.truncate(len(raw)-len(tail))
            else:
                with path.open('ab') as f:f.write(b'\n')
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(records):
                    raise ValueError(f'Too many records: {path}')
                rec = records[n]
                expected = dict(index=n, filename=rec[0], caption=str(rec[3]),
                                input_phrase=str(rec[3]), gt_xyxy=gt_box(rec))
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
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/pr1-grounding')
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
    if 'custom_official_rgb' in str(args.output):parser.error('Cannot write thermal results into RGB output')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    args.output = args.output.resolve()
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    protocol_path = args.output/'protocol.json'
    old = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'Kangheng/PR1-Qwen2-VL-2B-Grounding' or integrity.get('revision') != MODEL_REVISION:
        raise ValueError('Unexpected checkpoint repository/revision')
    expected = {'model.safetensors'}
    if not expected.issubset(integrity['sha256']):
        raise ValueError('Incomplete checkpoint SHA256 verification')
    settings = dict(model='Kangheng/PR1-Qwen2-VL-2B-Grounding', checkpoint_integrity=integrity,
        official_model_card_revision=MODEL_REVISION,
        official_code_revision=CODE_REVISION,
        official_zero_shot_source_sha256=sha256(ROOT/'vendor/PR1/eval/evaluate_grounding.py'),
        evaluator_sha256=sha256(Path(__file__)),
        runtime_versions={n:importlib.metadata.version(n) for n in ('torch','transformers','qwen-vl-utils','vllm')},
        parser_sha256=sha256(ROOT/'scripts/pr1_protocol.py'),
        processor_configuration_sha256={name:sha256(args.checkpoint/name) for name in
            ('config.json','preprocessor_config.json','tokenizer_config.json','added_tokens.json',
             'generation_config.json','chat_template.json')},
        input_modality='T', thermal_helper_sha256=sha256(ROOT/'scripts/pr1_thermal_pixels_zenith.py'), target_dataset_training=False, record_limit=args.limit,
        preprocessing='thermal uint8 first channel repeat3 lossless original-size PNG; official AutoProcessor + process_vision_info; native dynamic image size; no size override',
        precision='official vLLM dtype=auto; no quantization',
        prompt=build_prompt('{expression}'),
        generation=dict(temperature=0,repetition_penalty=1.05,max_tokens=512,skip_special_tokens=False),
        parsing='official extract_bbox_answer: regex precedence, box_start selects normalized1000 coordinates; otherwise float coordinates, int(x*1000) then scale back to pixels; no GT selection',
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
            prior_path=final if final.exists() else partial
            stats = inspect_saved(prior_path, records)
            if prior_path.exists():
                for i,line in enumerate(prior_path.open()):
                    row=json.loads(line);png,pixel_sha=thermal_png(resolve_image(args.data_root,records[i][0]))
                    if row.get('modality')!='T' or row.get('thermal_pixels_sha256')!=pixel_sha:raise ValueError('Cached thermal pixel mismatch')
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
    for name,expected_sha in integrity['sha256'].items():
        if sha256(args.checkpoint/name)!=expected_sha:raise ValueError(f'Checkpoint SHA256 mismatch: {name}')
    print('Official PR1 checkpoint SHA256 checks passed',flush=True)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = processor = None
    for p in plans:
        dataset, split, records = p['dataset'], p['split'], p['records']
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            if model is None:
                processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
                model = LLM(model=str(args.checkpoint),gpu_memory_utilization=0.7)
                sampling=SamplingParams(temperature=0,repetition_penalty=1.05,max_tokens=512,
                                        skip_special_tokens=False)
                atomic_json(args.output/'model_runtime.json',dict(
                    engine='vllm',vllm_version=importlib.metadata.version('vllm'),
                    processor_configuration=processor.image_processor.to_dict(),
                    sampling=str(sampling)))
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image = resolve_image(args.data_root,rec[0])
                    image,pixel_sha=thermal_png(image)
                    with Image.open(image) as source:
                        rgb = source.convert('RGB')
                    width, height = rgb.size
                    messages = [dict(role='user', content=[dict(type='image', image=str(image)),
                        dict(type='text', text=build_prompt(str(rec[3])))])]
                    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    image_inputs, _ = process_vision_info(messages)
                    probe=processor(text=[prompt],images=image_inputs,padding=True,return_tensors='pt')
                    if not (args.output/'first_input_geometry.json').exists():
                        atomic_json(args.output/'first_input_geometry.json',dict(original_size=[width,height],
                            image_grid_thw=probe['image_grid_thw'].tolist(),
                            patch_size=processor.image_processor.patch_size))
                    generated=model.generate([dict(prompt=prompt,multi_modal_data=dict(image=image_inputs[0]))],
                                             sampling_params=sampling,use_tqdm=False)
                    answer=generated[0].outputs[0]
                    response=answer.text
                    result = parse_response(response, width, height)
                    pred, gt = result['pred_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    invalid += int(pred is None)
                    stream.write(json.dumps(dict(modality='T',thermal_pixels_sha256=pixel_sha,index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]), width=width, height=height,
                        gt_xyxy=gt, iou=iou, response=response,
                        response_token_ids=list(answer.token_ids),finish_reason=answer.finish_reason, **result), ensure_ascii=False)+'\n')
                    stream.flush()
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
