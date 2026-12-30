#!/usr/bin/env python3
"""Pink thermal-only zero-shot evaluation following official model_vg_base_batch.py."""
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
sys.path.insert(0, str(ROOT/'vendor/Pink-official'))
from PIL import Image
from pink_protocol import build_prompts, parse_response
from pink_thermal_pixels_zenith import resolve_image,thermal_png
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
MODEL_REVISION = 'e4b2335acebcf609dfc5f5c0466dc5850486b9d5'
CODE_REVISION = '93a8048990348cb22a57ce48cf47a7c343b61d96'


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
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/pink-refcoco')
    parser.add_argument('--base-checkpoint', type=Path, default=ROOT/'checkpoints/llama2-7b-chat')
    parser.add_argument('--seed', type=int, default=0)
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
    if integrity.get('repo') != 'SY-Xuan/Pink_RefCOCO' or integrity.get('revision') != MODEL_REVISION:
        raise ValueError('Unexpected checkpoint repository/revision')
    if 'saved_parameters.pth' not in integrity['sha256']:
        raise ValueError('Missing verified Pink weights')
    base_integrity = json.loads((args.base_checkpoint/'integrity_verified.json').read_text())
    # Meta official metadata revision f5db02db724555f92da89c216ac04704f23d4590.
    expected_base = {
        'model-00001-of-00002.safetensors': '66dec18c9f1705b9387d62f8485f4e7d871ca388718786737ed3c72dbfaac9fb',
        'model-00002-of-00002.safetensors': '0fd6895090da1b2ccffdb93964847709a3b31e6b69fe7dc5a480dce37c811b1d',
    }
    if not expected_base or any(base_integrity['sha256'].get(k) != v for k,v in expected_base.items()):
        raise ValueError('Llama base must match official Meta shard SHA256 values')
    settings = dict(model='SY-Xuan/Pink_RefCOCO', checkpoint_integrity=integrity,
        base_integrity=base_integrity, official_base_sha256=expected_base,
        official_code_revision=CODE_REVISION,
        source_sha256={str(p.relative_to(ROOT/'vendor/Pink-official')):sha256(p)
            for p in sorted((ROOT/'vendor/Pink-official/pink').rglob('*.py'))},
        parser_sha256=sha256(ROOT/'scripts/pink_protocol.py'),
        runtime_loader_sha256=sha256(ROOT/'scripts/pink_runtime.py'),
        checkpoint_configuration_sha256={name:sha256(args.checkpoint/name) for name in
            ('config.json','generation_config.json','tokenizer_config.json')},
        runtime_versions={n:importlib.metadata.version(n) for n in
            ('torch','torchvision','transformers','accelerate','sentencepiece')},
        vision_integrity=json.loads((ROOT/'checkpoints/clip-vit-large-patch14/integrity_verified.json').read_text()),
        input_modality='T', thermal_helper_sha256=sha256(ROOT/'scripts/pink_thermal_pixels_zenith.py'), target_dataset_training=False, record_limit=args.limit,
        preprocessing='thermal uint8 first channel repeat3 lossless original-size PNG; official BaseDataset._construct_transforms: square224 BICUBIC; CLIP normalization; no padding',
        precision='official REC: FP16 LLM/lm_head; CLIP/projector/adapters retain official load dtype; no quantization',
        prompt='official random.choice(VisualGrounding) and llamav2; seeded per split; unused grounding-caption random draw retained',
        seed=args.seed,
        generation=dict(do_sample=False,num_beams=1,temperature=0.7,max_new_tokens=1024),
        parsing='official eval_vg regex: exactly four matches of digit dot three decimals; scale x/y by original width/height',
        metric='benchmark float32 IoU >=0.5/0.7, invalid counts as miss; differs from official Pink inclusive-pixel IoU and strict >0.5')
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
            stats = inspect_saved(final if final.exists() else partial, records)
            prompts = build_prompts([str(rec[3]) for rec in records], seed=args.seed)
            prior_path = final if final.exists() else partial
            if prior_path.exists():
                for i, line in enumerate(prior_path.open()):
                    row=json.loads(line)
                    png,pixel_sha=thermal_png(resolve_image(args.data_root,records[i][0]))
                    if row.get('modality')!='T' or row.get('thermal_pixels_sha256')!=pixel_sha:
                        raise ValueError('Cached thermal pixel identity mismatch')
                    if row.get('prompt') != prompts[i]:
                        raise ValueError(f'Prompt mismatch on resume: {prior_path}:{i}')
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final file: {final}')
            plans.append(dict(dataset=dataset, split=split, records=records, full_n=full_n,
                              ann_hash=ann_hash, final=final, partial=partial, stats=stats, prompts=prompts))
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
    for directory,manifest in [(args.checkpoint,integrity),(args.base_checkpoint,base_integrity),(ROOT/'checkpoints/clip-vit-large-patch14',settings['vision_integrity'])]:
        for name,expected in manifest['sha256'].items():
            if sha256(directory/name)!=expected:raise ValueError(f'Checkpoint SHA256 mismatch: {directory/name}')
    print('Pink/base/CLIP checkpoint SHA256 checks passed',flush=True)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = tokenizer = image_processor = None
    for p in plans:
        dataset, split, records = p['dataset'], p['split'], p['records']
        n, c50, c70, invalid, iou_sum = p['stats']
        saved, started = n, time.perf_counter()
        if not p['final'].exists():
            if model is None:
                from pink_runtime import load_model
                tokenizer, model, image_processor = load_model(args.checkpoint, args.base_checkpoint,
                    args.device, args.output)
                started = time.perf_counter()
            p['partial'].parent.mkdir(parents=True, exist_ok=True)
            print(f'{dataset}/{split}: starting {saved}/{len(records)}', flush=True)
            with p['partial'].open('a', encoding='utf-8') as stream:
                for index in range(saved, len(records)):
                    rec = records[index]
                    image = resolve_image(args.data_root,rec[0])
                    png,pixel_sha=thermal_png(image)
                    with Image.open(png) as source:
                        rgb = source.convert('RGB')
                    width, height = rgb.size
                    image_tensor = image_processor(rgb).unsqueeze(0).to(args.device)
                    prompt = p['prompts'][index]
                    encoded = tokenizer([prompt], return_tensors='pt', padding='longest',
                        max_length=tokenizer.model_max_length, truncation=True).to(args.device)
                    with torch.inference_mode():
                        output_ids = model.generate(encoded.input_ids, images=image_tensor,
                            has_images=[True], attention_mask=encoded.attention_mask,
                            do_sample=False, num_beams=1, temperature=0.7, max_new_tokens=1024)
                    response_ids = output_ids[:, encoded.input_ids.shape[1]:]
                    response = tokenizer.batch_decode(response_ids, skip_special_tokens=True)[0].strip()
                    result = parse_response(response, width, height)
                    pred, gt = result['pred_xyxy'], gt_box(rec)
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7); iou_sum += iou
                    invalid += int(pred is None)
                    stream.write(json.dumps(dict(modality='T',thermal_pixels_sha256=pixel_sha,index=index, filename=rec[0], caption=str(rec[3]),
                        input_phrase=str(rec[3]), width=width, height=height,
                        gt_xyxy=gt, iou=iou, response=response, prompt=prompt,
                        response_token_ids=response_ids[0].cpu().tolist(), **result), ensure_ascii=False)+'\n')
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
