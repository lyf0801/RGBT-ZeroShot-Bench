#!/usr/bin/env python3
"""RGB-T grounding with frozen-feature addition for VLX-Seek + WeDetect-Uni."""
from __future__ import annotations

import argparse
from datetime import timedelta
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from vlxseek_thermal_pixels_zenith import resolve_image as resolve_thermal, thermal_png

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '6d1925f932ee6f0a8790b15420f403ee8f8e8f6a'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_rgb(data_root, filename):
    source = Path(data_root) / 'rgbtvg/rgbtvg-images/all/rgb' / filename
    if source.is_file():
        return source
    if source.is_symlink():
        target = Path(os.readlink(source))
        if target.is_absolute() and str(target).startswith('../../'):
            rel = str(target)[len('../../'):]
            data_home = ROOT.parents[1]
            relocated = data_home / rel
            if relocated.is_file():
                return relocated
        elif not target.is_absolute():
            relocated = source.parent / target
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(source)


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'checkpoints/vlx-seek-1.5-10b')
    parser.add_argument('--proposal-checkpoint', type=Path,
                        default=ROOT / 'checkpoints/wedetect-base-uni/wedetect_base_uni.pth')
    parser.add_argument('--data-root', type=Path,
                        default=ROOT.parent / 'dataset_and_pretrain_model/datasets/VG/image_data')
    parser.add_argument('--split-root', type=Path,
                        default=ROOT.parent / 'dataset_and_pretrain_model/datasets/VG/ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--reset-empty-protocol', action='store_true',
                        help='reset a failed protocol only if ALL prediction files are empty')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error('require num_shards >= 1 and 0 <= shard-id < num-shards')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', str(args.shard_id)))
    distributed = world_size > 1
    if args.num_shards != world_size:
        parser.error(f'--num-shards={args.num_shards} must match WORLD_SIZE={world_size}')
    if distributed:
        if not torch.cuda.is_available():
            parser.error('Distributed VLX RGB-T requires CUDA')
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend='nccl', timeout=timedelta(hours=24))
        args.shard_id = rank
        args.device = f'cuda:{local_rank}'

    for path in (args.model / 'model.safetensors', args.model / 'integrity_verified.json',
                 args.proposal_checkpoint, args.proposal_checkpoint.parent / 'integrity_verified.json'):
        if not path.is_file():
            raise FileNotFoundError(path)
    integrity = json.loads((args.model / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'omlab/VLX-Seek-1.5-10B' or integrity.get('revision') != REVISION:
        raise ValueError('VLX checkpoint is not the pinned official revision')
    proposal_integrity = json.loads((args.proposal_checkpoint.parent / 'integrity_verified.json').read_text())
    if rank == 0 or not distributed:
        for name, expected in integrity['sha256'].items():
            path = args.model / name
            if path.is_file() and sha256(path) != expected:
                raise ValueError(f'VLX checkpoint SHA256 mismatch: {name}')
        if sha256(args.proposal_checkpoint) != proposal_integrity['sha256'][args.proposal_checkpoint.name]:
            raise ValueError('WeDetect checkpoint SHA256 mismatch')
        print('VLX-Seek and WeDetect-Uni checkpoint SHA256 checks passed', flush=True)

    plans, annotation_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_count = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                if not str(record[3]).strip():
                    raise ValueError(f'Empty expression in {annotation}')
                resolve_rgb(args.data_root, record[0])
                resolve_thermal(args.data_root, record[0])
            annotation_hashes[f'{dataset}/{split}'] = sha256(annotation)
            indices = list(range(args.shard_id, len(records), args.num_shards))
            shard_records = [records[index] for index in indices]
            plans.append((dataset, split, shard_records, full_count, indices))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} expressions, '
          f'shard={args.shard_id}/{args.num_shards}', flush=True)
    if args.check_only:
        return

    args.output = args.output.resolve()
    lock = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        lock = (args.output / '.evaluation.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Output already in use: {args.output}') from error
    if distributed:
        torch.distributed.barrier()
    work_output = args.output / '.shards' / f'rank_{rank:02d}' if distributed else args.output
    work_output.mkdir(parents=True, exist_ok=True)

    runtime_path = Path(__file__).with_name('vlxseek_rgbt_runtime.py')
    from vlxseek_rgbt_runtime import Runtime

    settings = dict(
        model='omlab/VLX-Seek-1.5-10B', revision=REVISION,
        proposal_model='WeDetect-Base-Uni', proposal_integrity=proposal_integrity,
        vlx_integrity=integrity, input_modality='RGB-T',
        fusion='same frozen weights separately encode RGB and original uint8 T channel0 repeated to 3 channels; raw elementwise A+B at all native visual branches',
        fusion_operator='A+B (no averaging, learned layer or dimension change)',
        fusion_points={
            'WeDetect-Uni': 'four native ConvNeXt stage maps before unchanged neck/head; official 640 letterbox and top-100 proposals',
            'VLX primary': 'Qwen3.5-VL pooled image tokens before unchanged VLX mm_projector',
            'VLX auxiliary': 'C-RADIO pyramid maps before unchanged ROI visual-prompt extractor/projector',
        },
        prompt='official VLX-Seek grounding_single template; proposal generation is image-only',
        generation=dict(do_sample=False, num_beams=1, max_new_tokens=2048, use_cache=True),
        output_rule='first valid native model-selected result_bbox_list box; no GT selection',
        thermal_conversion='original uint8 first channel repeated to three channels; no resize before native processors',
        preprocessing='original RGB and repeated-channel T each enter unchanged WeDetect/VLX processors',
        evaluator_sha256=sha256(Path(__file__).resolve()), runtime_sha256=sha256(runtime_path),
        resume_guard_sha256=sha256(ROOT / 'scripts/rgbt_empty_protocol.py'),
        source_runtime_sha256=sha256(ROOT / 'scripts/vlxseek_runtime_zenith.py'),
        thermal_processor_sha256=sha256(ROOT / 'scripts/vlxseek_thermal_pixels_zenith.py'),
        annotations=annotation_hashes, limit=args.limit,
        iou='float32 continuous xyxy; Acc@0.5 and Acc@0.7',
    )
    protocol = args.output / 'protocol.json'
    old_protocol = json.loads(protocol.read_text()) if protocol.exists() else {}
    from rgbt_empty_protocol import ensure_compatible
    execution = dict(execution_shards=args.num_shards,
                     execution_assignment='global_sample_index_mod_num_shards',
                     datasets=args.datasets, splits=args.splits)
    if rank == 0:
        ensure_compatible(protocol, {**settings, **execution}, resume=args.resume,
                          reset_empty=args.reset_empty_protocol)
    if distributed:
        torch.distributed.barrier()

    if rank == 0:
        atomic_json(protocol, dict(**settings,
                                   datasets=args.datasets, splits=args.splits,
                                   execution_shards=args.num_shards,
                                   execution_assignment='global_sample_index_mod_num_shards'))
    shard_protocol = work_output / 'protocol.json'
    shard_settings = dict(**settings,
                          datasets=args.datasets, splits=args.splits,
                          execution_shards=args.num_shards,
                          execution_assignment='global_sample_index_mod_num_shards',
                          shard_id=args.shard_id)
    if distributed:
        ensure_compatible(shard_protocol, shard_settings, resume=args.resume,
                          reset_empty=args.reset_empty_protocol)
    atomic_json(shard_protocol, shard_settings)

    metrics_path = work_output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    predictor = None
    for dataset, split, records, full_count, indices in plans:
        prediction_file = work_output / dataset / f'{split}_predictions.jsonl'
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        rows = read_rows(prediction_file, repair_tail=True)
        if len(rows) > len(records):
            raise ValueError(f'Too many cached rows: {prediction_file}')
        n = correct50 = correct70 = invalid = multi_box = 0
        iou_sum = 0.0
        for local_index, row in enumerate(rows):
            index = indices[local_index]
            record = records[local_index]
            gt = gt_box(record)
            if (row.get('index') != index or row.get('filename') != record[0]
                    or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt):
                raise ValueError(f'Resume sample mismatch: {prediction_file}:{index}')
            prediction = row.get('pred_xyxy')
            candidates = row.get('candidate_boxes', [])
            if prediction != (candidates[0] if candidates else None):
                raise ValueError(f'Resume box selection mismatch: {prediction_file}:{index}')
            iou = box_iou_float32(prediction, gt) if prediction else 0.0
            if not math.isclose(iou, row.get('iou', -1), abs_tol=1e-5):
                raise ValueError(f'Resume IoU mismatch: {prediction_file}:{index}')
            n += 1
            correct50 += int(iou >= .5)
            correct70 += int(iou >= .7)
            invalid += int(prediction is None)
            multi_box += int(len(candidates) > 1)
            iou_sum += iou

        print(f'{dataset}/{split}: resuming shard={args.shard_id} {n}/{len(records)}', flush=True)
        if n < len(records) and predictor is None:
            predictor = Runtime(args.model, args.proposal_checkpoint, args.device, ROOT)
            atomic_json(work_output / 'loading_info.json', predictor.loading)
            print('Strict VLX load and WeDetect native checkpoint load passed', flush=True)
        started = time.perf_counter()
        with prediction_file.open('a', encoding='utf-8') as output:
            for local_index in range(n, len(records)):
                index = indices[local_index]
                record = records[local_index]
                rgb_path = resolve_rgb(args.data_root, record[0])
                thermal_source = resolve_thermal(args.data_root, record[0])
                thermal_path, thermal_hash = thermal_png(thermal_source)
                with Image.open(rgb_path) as image:
                    rgb = image.convert('RGB')
                with Image.open(thermal_path) as thermal_file:
                    thermal_size = thermal_file.size
                if rgb.size != thermal_size:
                    raise ValueError(f'RGB/T dimensions differ: {record[0]}')
                result = predictor(rgb_path, thermal_path, str(record[3]))
                gt = gt_box(record)
                prediction = result['pred_xyxy']
                iou = box_iou_float32(prediction, gt) if prediction else 0.0
                append_row(output, dict(
                    index=index, filename=record[0], caption=str(record[3]),
                    width=rgb.width, height=rgb.height, gt_xyxy=gt, iou=iou,
                    modality='RGB-T', fusion='A+B', thermal_rgb_sha256=thermal_hash,
                    **result,
                ))
                n += 1
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(prediction is None)
                multi_box += int(len(result['candidate_boxes']) > 1)
                iou_sum += iou
                if n % 20 == 0 or n == len(records):
                    print(f'{dataset}/{split} shard={args.shard_id} {n}/{len(records)} '
                          f'global_index={index} Acc50={100*correct50/n:.2f} '
                          f'Acc70={100*correct70/n:.2f} invalid={invalid} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
                audit_file = work_output / 'first_fusion_audit.json'
                if local_index == 0 and not audit_file.exists():
                    atomic_json(audit_file, result['fusion_audit'])

        metrics.setdefault(dataset, {})[split] = dict(
            n=n, full_split_n=full_count, complete=n == full_count,
            acc50=correct50 / max(n, 1), acc70=correct70 / max(n, 1),
            correct50=correct50, correct70=correct70, invalid=invalid,
            multi_box_responses=multi_box, mean_iou=iou_sum / max(n, 1),
            prediction_file=str(prediction_file),
        )
        atomic_json(metrics_path, metrics)
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        if distributed:
            merged_metrics = {}
            for dataset, split, _, full_count, _ in plans:
                annotation = split_path(args.split_root, dataset, split)
                records = torch.load(annotation, map_location='cpu', weights_only=False)
                if args.limit:
                    records = records[:args.limit]
                rows = []
                for worker_rank in range(world_size):
                    shard_file = (args.output / '.shards' / f'rank_{worker_rank:02d}' /
                                  dataset / f'{split}_predictions.jsonl')
                    shard_rows = read_rows(shard_file)
                    expected = list(range(worker_rank, len(records), world_size))
                    if [row.get('index') for row in shard_rows] != expected:
                        raise ValueError(f'Shard {worker_rank} has missing, duplicate or reordered indices: {shard_file}')
                    rows.extend(shard_rows)
                rows.sort(key=lambda row: row['index'])
                if [row.get('index') for row in rows] != list(range(len(records))):
                    raise ValueError(f'Merged split has incomplete or duplicate indices: {dataset}/{split}')
                merged_file = args.output / dataset / f'{split}_predictions.jsonl'
                merged_file.parent.mkdir(parents=True, exist_ok=True)
                merged_tmp = merged_file.with_suffix('.jsonl.merge.tmp')
                with merged_tmp.open('w', encoding='utf-8') as output:
                    for row in rows:
                        append_row(output, row)
                merged_tmp.replace(merged_file)
                correct50 = correct70 = invalid = multi_box = 0
                iou_sum = 0.0
                for record, row in zip(records, rows):
                    gt = gt_box(record)
                    if row.get('gt_xyxy') != gt:
                        raise ValueError(f'Ground truth changed during merge: {dataset}/{split}:{row["index"]}')
                    prediction = row.get('pred_xyxy')
                    if prediction != (row.get('candidate_boxes') or [None])[0]:
                        raise ValueError(f'First-box selection mismatch during merge: {dataset}/{split}:{row["index"]}')
                    iou = box_iou_float32(prediction, gt) if prediction else 0.0
                    if not math.isclose(iou, row.get('iou', -1), abs_tol=1e-5):
                        raise ValueError(f'IoU mismatch during merge: {dataset}/{split}:{row["index"]}')
                    correct50 += int(iou >= .5)
                    correct70 += int(iou >= .7)
                    invalid += int(prediction is None)
                    multi_box += int(len(row.get('candidate_boxes', [])) > 1)
                    iou_sum += iou
                merged_metrics.setdefault(dataset, {})[split] = dict(
                    n=len(rows), full_split_n=full_count, complete=len(rows) == full_count,
                    correct50=correct50, correct70=correct70, invalid=invalid,
                    multi_box_responses=multi_box, acc50=correct50 / max(len(rows), 1),
                    acc70=correct70 / max(len(rows), 1), mean_iou=iou_sum / max(len(rows), 1),
                    execution_shards=world_size,
                    assignment='global_sample_index_mod_num_shards',
                    prediction_file=str(merged_file))
            atomic_json(args.output / 'metrics.json', merged_metrics)
            for worker_rank in range(world_size):
                shard_root = args.output / '.shards' / f'rank_{worker_rank:02d}'
                audit = shard_root / 'first_fusion_audit.json'
                if audit.is_file():
                    atomic_json(args.output / 'first_fusion_audit.json', json.loads(audit.read_text()))
                loading = shard_root / 'loading_info.json'
                if loading.is_file() and not (args.output / 'loading_info.json').exists():
                    atomic_json(args.output / 'loading_info.json', json.loads(loading.read_text()))
            metrics = merged_metrics
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)

    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
