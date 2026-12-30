#!/usr/bin/env python3
"""Frozen-weight RGB-T feature-sum adaptation of VisionLLMv2's official REC path."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/VisionLLM/VisionLLMv2'
os.environ['VISIONLLMV2_GROUNDING_ONLY'] = '1'
sys.path[:0] = [str(SOURCE), str(ROOT), str(ROOT / 'scripts')]

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor
from datasets.rgbt_grounding import split_path
from verify_mllm_zero_shot import box_iou_float32
from visionllmv2_protocol import prepare_inputs, select_box, official_postprocessor
from visionllmv2_thermal_pixels import resolve_image as resolve_thermal, thermal_png

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'd8f7d65a38b6ba68d0317b6bfdd54ef210a70650'
SOURCE_REVISION = '148cc93b7228e7ea216109636b49ada1ee850a5f'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    temp.replace(path)


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def resolve_rgb(root, filename):
    path = root / 'rgbtvg/rgbtvg-images/all/rgb' / filename
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def prepare_rgbt(rgb_path, thermal_path, phrase, tokenizer, processor, num_embs):
    rgb_batch, rgb_meta = prepare_inputs(rgb_path, phrase, tokenizer, processor, num_embs)
    t_batch, t_meta = prepare_inputs(thermal_path, phrase, tokenizer, processor, num_embs)
    if not torch.equal(rgb_batch['input_ids'], t_batch['input_ids']):
        raise ValueError('RGB and T REC text tokenization differs')
    if not torch.equal(rgb_batch['attention_mask'], t_batch['attention_mask']):
        raise ValueError('RGB and T attention masks differ')
    if rgb_batch['images'][0].shape != t_batch['images'][0].shape:
        raise ValueError('RGB and T dynamic tile layouts differ')
    if rgb_batch['images_aug'][0].shape != t_batch['images_aug'][0].shape:
        raise ValueError('RGB and T detector resize geometries differ')
    if rgb_meta['original_size'] != t_meta['original_size']:
        raise ValueError('RGB and T original image geometries differ')
    if torch.equal(rgb_batch['images'][0], t_batch['images'][0]):
        raise ValueError('RGB and T any-resolution image tensors unexpectedly match')
    if torch.equal(rgb_batch['images_aug'][0], t_batch['images_aug'][0]):
        raise ValueError('RGB and T detector image tensors unexpectedly match')
    return rgb_batch, t_batch, rgb_meta


def inspect_saved(path, records, dataset, split):
    count = correct50 = correct70 = invalid = 0
    iou_sum = 0.0
    rows = []
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if count >= len(records):
                    raise ValueError(f'Too many prediction rows: {path}')
                rec = records[count]
                expected = dict(index=count, dataset=dataset, split=split,
                                filename=rec[0], caption=str(rec[3]), gt_xyxy=gt_box(rec),
                                input_modality='RGB+T')
                if any(row.get(key) != value for key, value in expected.items()):
                    raise ValueError(f'Annotation identity mismatch: {path}:{count}')
                pred = row.get('pred_xyxy')
                iou = float(box_iou_float32(pred, row['gt_xyxy'])) if pred is not None else 0.0
                if abs(iou - float(row['iou'])) > 1e-5:
                    raise ValueError(f'IoU mismatch: {path}:{count}')
                audit = row.get('fusion_audit', {})
                required = ('clip_fusion_exact', 'dino_fusion_exact',
                            'dino_position_unchanged', 'clip_decoder_consumer_exact',
                            'detector_encoder_consumer_exact')
                if row.get('fusion') != 'raw_A+B' or not all(audit.get(key) for key in required):
                    raise ValueError(f'Missing RGB-T fusion audit: {path}:{count}')
                count += 1
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(pred is None)
                iou_sum += iou
                rows.append(row)
    return rows


def summarize(rows, full_count):
    count = len(rows)
    ious = [float(row['iou']) for row in rows]
    return dict(n=count, full_split_n=full_count, complete=count == full_count,
                correct50=sum(value >= .5 for value in ious),
                correct70=sum(value >= .7 for value in ious),
                invalid=sum(row['pred_xyxy'] is None for row in rows),
                acc50=sum(value >= .5 for value in ious) / max(count, 1),
                acc70=sum(value >= .7 for value in ious) / max(count, 1),
                mean_iou=sum(ious) / max(count, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/visionllmv2')
    parser.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    args.output = args.output.resolve()
    if args.output.name == 'full' and args.limit is not None:
        parser.error('Limited smoke output cannot use a production full directory')
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists; use --resume: {args.output}')
    if args.checkpoint.resolve() != (ROOT / 'checkpoints/visionllmv2').resolve():
        raise ValueError('This entry is pinned to the locally verified VisionLLMv2 checkpoint')
    integrity = json.loads((args.checkpoint / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'OpenGVLab/VisionLLMv2' or integrity.get('revision') != REVISION:
        raise ValueError('Unexpected VisionLLMv2 checkpoint provenance')
    weight_index = json.loads((args.checkpoint / 'pytorch_model.bin.index.json').read_text())
    if not set(weight_index['weight_map'].values()).issubset(integrity['sha256']):
        raise ValueError('Checkpoint integrity manifest omits active model shards')

    old_path = args.output / 'protocol.json'
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    source_hashes = {
        name: sha256(SOURCE / name) for name in (
            'visionllmv2/model/modeling_visionllmv2.py',
            'visionllmv2/model/grounding_dino/modeling_ov_grounding_dino_mask_dn.py',
            'visionllmv2/datasets/refcoco_llava.py',
            'visionllmv2/eval/eval_det.py')}
    evaluator_hashes = {name: sha256(ROOT / name) for name in (
        'scripts/evaluate_visionllmv2_rgbt.py', 'scripts/visionllmv2_rgbt_runtime.py',
        'scripts/visionllmv2_protocol.py', 'scripts/visionllmv2_thermal_pixels.py',
        'scripts/custom_tasks/visionllmv2_rgbt.sh')}
    settings = dict(
        model='OpenGVLab/VisionLLMv2', weight_revision=REVISION,
        source_revision=SOURCE_REVISION, checkpoint_integrity=integrity,
        source_sha256=source_hashes, evaluator_sha256=evaluator_hashes,
        input_modality='RGB+T', target_dataset_training=False,
        data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
        record_limit=args.limit,
        precision='official BF16, no quantization',
        preprocessing='RGB and uint8 thermal first channel repeated to three channels separately use official 336 dynamic anyres CLIP preprocessing; separate official MMCV Resize keep_ratio 1333x800 + ImageNet normalization for GroundingDINO',
        task='official RefCocoLlavaDataset REC question, fixed Yes,it is [GRD][EMB] answer template; forward only, no GT or autoregressive generation',
        fusion='frozen raw elementwise A+B at both native visual branches: CLIP hidden states before vl_bridge; GroundingDINO multi-scale conv-backbone maps before input projections; preserve one copy of position embeddings and original text-conditioned decoders',
        roi='no regions/ROI supplied by the REC dataset path; the model native zero-contribution dummy region path remains untouched',
        selection='official post_process_det_gdino(num_classes=1, topk=1, threshold=0)',
        omitted_tools=['unipose', 'stable_diffusion', 'instruct_pix2pix'],
        metrics='float32 continuous IoU >=0.5/0.7; invalid boxes are misses; runtime errors abort',
        datasets=args.datasets, splits=args.splits)
    if nonempty:
        for key, value in settings.items():
            if old.get(key) != value:
                raise ValueError(f'Incompatible RGB-T resume protocol: {key}')

    plans = []
    unique = {}
    annotation_hashes = {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            annotation_hash = sha256(annotation)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_count = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                if len(record) < 4 or not str(record[3]).strip():
                    raise ValueError(f'Invalid REC annotation: {annotation}')
                filename = str(record[0])
                if filename not in unique:
                    rgb = resolve_rgb(args.data_root, filename)
                    thermal_source = resolve_thermal(args.data_root, filename)
                    thermal_image, thermal_digest = thermal_png(thermal_source)
                    with Image.open(rgb) as image:
                        rgb_size = image.size
                    with Image.open(thermal_image) as image:
                        t_size = image.size
                    if rgb_size != t_size:
                        raise ValueError(f'RGB/T original dimensions differ: {filename}')
                    unique[filename] = (rgb, thermal_image, thermal_digest, rgb_size)
            annotation_hashes[f'{dataset}/{split}'] = annotation_hash
            plans.append(dict(dataset=dataset, split=split, records=records,
                              full_count=full_count, annotation_hash=annotation_hash))
    settings['annotations'] = annotation_hashes
    if nonempty:
        for key, value in settings.items():
            if old.get(key) != value:
                raise ValueError(f'Incompatible RGB-T resume protocol: {key}')
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p["records"]) for p in plans)} records, '
          f'{len(unique)} paired RGB/T images', flush=True)
    if args.check_only:
        return

    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if old_path.exists():
        old = json.loads(old_path.read_text())
        if old != settings:
            raise ValueError('RGB-T protocol changed after preflight')
    elif any(args.output.rglob('*_predictions.jsonl')):
        raise ValueError('Prediction rows exist without protocol.json')
    else:
        atomic(old_path, settings)

    from visionllmv2.model.configuration_visionllmv2 import VisionLLMv2Config
    from visionllmv2.model.modeling_visionllmv2 import VisionLLMv2Model
    from visionllmv2.util.misc import dict_to_cuda
    from visionllmv2_rgbt_runtime import Runtime

    metrics_path = args.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = tokenizer = processor = runtime = postprocess = None
    for plan in plans:
        dataset, split, records = plan['dataset'], plan['split'], plan['records']
        final = args.output / dataset / f'{split}_predictions.jsonl'
        partial = final.with_suffix('.jsonl.tmp')
        if final.exists() and partial.exists():
            raise ValueError(f'Both final and partial prediction files exist: {final}')
        path = final if final.exists() else partial
        rows = inspect_saved(path, records, dataset, split)
        if final.exists() and len(rows) != len(records):
            raise ValueError(f'Incomplete final predictions: {final}')
        print(f'{dataset}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
        if len(rows) < len(records):
            if model is None:
                config_data = json.loads((args.checkpoint / 'config.json').read_text())
                config_data.update(use_unipose=False, use_sd=False, use_ip2p=False)
                config = VisionLLMv2Config(**config_data)
                config.pretrained_vl_bridge = None
                config.llm_config._flash_attn_2_enabled = True
                model, loading = VisionLLMv2Model.from_pretrained(
                    args.checkpoint, config=config, torch_dtype=torch.bfloat16,
                    local_files_only=True, low_cpu_mem_usage=True,
                    output_loading_info=True)
                if loading['missing_keys'] or loading['mismatched_keys'] or loading['error_msgs']:
                    raise ValueError(f'Incomplete active model weights: {loading}')
                allowed = ('unipose.', 'sd.', 'ip2p.')
                unexpected = [key for key in loading['unexpected_keys']
                               if not key.startswith(allowed)]
                if unexpected:
                    raise ValueError(f'Unexpected active checkpoint keys: {unexpected}')
                atomic(args.output / 'loading_audit.json', loading)
                tokenizer = AutoTokenizer.from_pretrained(
                    args.checkpoint, local_files_only=True, use_fast=False,
                    model_max_length=4096, padding_side='right', add_eos_token=False)
                processor = CLIPImageProcessor.from_pretrained(
                    args.checkpoint, local_files_only=True)
                model.init_special_token_ids(tokenizer)
                model = model.cuda().eval().requires_grad_(False)
                if any(parameter.requires_grad for parameter in model.parameters()):
                    raise ValueError('RGB-T evaluation must use the frozen checkpoint')
                postprocess = official_postprocessor()
                runtime = Runtime(model)
                atomic(args.output / 'model_runtime.json', dict(
                    parameters=sum(parameter.numel() for parameter in model.parameters()),
                    trainable_parameters=sum(parameter.numel() for parameter in model.parameters()
                                             if parameter.requires_grad),
                    dtype=str(next(model.parameters()).dtype), num_embs=model.num_embs,
                    use_gdino=model.use_gdino, use_region_encoder=model.use_region_encoder,
                    single_process=True, gpu=torch.cuda.get_device_name(0)))
                print('VisionLLMv2 RGB-T loaded: native CLIP + GroundingDINO branch A+B; single GPU',
                      flush=True)
            final.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            with partial.open('a', encoding='utf-8') as stream:
                for index in range(len(rows), len(records)):
                    record = records[index]
                    filename, phrase = str(record[0]), str(record[3])
                    rgb_path, thermal_path, thermal_hash, (width, height) = unique[filename]
                    rgb_batch, t_batch, geometry = prepare_rgbt(
                        rgb_path, thermal_path, phrase, tokenizer, processor, model.num_embs)
                    if geometry['original_size'] != [width, height]:
                        raise ValueError('Preprocessor source geometry differs from paired image index')
                    batch = dict_to_cuda(rgb_batch)
                    thermal_images = t_batch['images'][0].to(
                        device='cuda', dtype=batch['images'][0].dtype)
                    thermal_aug = t_batch['images_aug'][0].to(
                        device='cuda', dtype=batch['images_aug'][0].dtype)
                    with torch.inference_mode():
                        output, fusion_audit = runtime(batch, thermal_images, thermal_aug)
                    result = select_box(output, width, height, postprocess)
                    target = gt_box(record)
                    iou = float(box_iou_float32(result['pred_xyxy'], target)) \
                        if result['pred_xyxy'] is not None else 0.0
                    row = dict(index=index, dataset=dataset, split=split, filename=filename,
                               caption=phrase, width=width, height=height, gt_xyxy=target,
                               thermal_rgb_sha256=thermal_hash, input_modality='RGB+T',
                               fusion='raw_A+B', fusion_audit=fusion_audit, iou=iou,
                               inference_seconds=time.perf_counter() - started,
                               geometry=geometry, **result)
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    stream.flush()
                    rows.append(row)
                    if len(rows) == 1:
                        atomic(args.output / 'first_fusion_audit.json', fusion_audit)
                    if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {len(rows)}/{len(records)} '
                              f'Acc50={100*sum(float(r["iou"]) >= .5 for r in rows)/len(rows):.2f} '
                              f'Acc70={100*sum(float(r["iou"]) >= .7 for r in rows)/len(rows):.2f} '
                              f'invalid={sum(r["pred_xyxy"] is None for r in rows)} '
                              f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
                    del output, batch, t_batch, rgb_batch
            partial.replace(final)
        metrics.setdefault(dataset, {})[split] = summarize(rows, plan['full_count']) | {
            'annotation_sha256': plan['annotation_hash'], 'prediction_file': str(final)}
        atomic(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
