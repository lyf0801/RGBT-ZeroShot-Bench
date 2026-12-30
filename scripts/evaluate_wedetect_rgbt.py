#!/usr/bin/env python3
"""RGB-T evaluation using official WeDetect Base-Uni proposals and Ref-4B scoring."""
import argparse
from datetime import timedelta
import fcntl
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import os
import sys
import time

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.rgbt_grounding import split_path
from wedetect_protocol import build_prompt, validate_selection
from rexseek_resume import read_rows, append_row, atomic_json
from verify_mllm_zero_shot import box_iou_float32
from wedetect_thermal_pixels import thermal_png

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = '990e6a9320e0a04f08c6c1e9760c3f0e8f6ba9ef'
BASE_UNI_SHA256 = 'e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def resolve_modality(root, modality, filename):
    path = root / 'rgbtvg/rgbtvg-images/all' / modality / filename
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


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def load_pair(data_root, filename):
    rgb_path = resolve_modality(data_root, 'rgb', filename)
    thermal_path = resolve_modality(data_root, 'ir', filename)
    with Image.open(rgb_path) as image:
        rgb = image.convert('RGB')
    thermal_png_path, thermal_pixel_hash = thermal_png(thermal_path)
    with Image.open(thermal_png_path) as image:
        thermal = image.convert('RGB')
    if rgb.size != thermal.size:
        raise ValueError(f'RGB/T dimensions differ for {filename}: {rgb.size} vs {thermal.size}')
    rgb_pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
    return rgb, thermal, rgb_pixel_hash, thermal_pixel_hash


def saved_stats(path, records, data_root, partial=False, indices=None):
    rows = read_rows(path, repair_tail=partial)
    if len(rows) > len(records):
        raise ValueError(f'Too many saved rows: {path}')
    indices = list(range(len(records))) if indices is None else indices
    if len(indices) != len(records):
        raise ValueError('Saved-row index map does not match the selected records')
    correct50 = correct70 = invalid = 0
    iou_sum = 0.0
    for local_index, row in enumerate(rows):
        index = indices[local_index]
        record = records[local_index]
        gt = gt_box(record)
        expected = dict(index=index, filename=record[0], caption=str(record[3]),
                        input_phrase=str(record[3]), gt_xyxy=gt)
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Annotation identity mismatch: {path}:{index}')
        rgb, thermal, rgb_hash, thermal_hash = load_pair(data_root, record[0])
        if row.get('rgb_pixels_sha256') != rgb_hash or row.get('thermal_pixels_sha256') != thermal_hash:
            raise ValueError(f'RGB/T image identity mismatch: {path}:{index}')
        parsed = validate_selection(row)
        if any(row.get(key) != value for key, value in parsed.items()):
            raise ValueError(f'Saved single-box selection mismatch: {path}:{index}')
        pred = parsed['pred_xyxy']
        iou = box_iou_float32(pred, gt) if pred is not None else 0.0
        if abs(iou - row.get('iou', -1)) > 1e-5:
            raise ValueError(f'Saved IoU mismatch: {path}:{index}')
        if row.get('width') != rgb.width or row.get('height') != rgb.height:
            raise ValueError(f'Saved image geometry mismatch: {path}:{index}')
        correct50 += int(iou >= .5)
        correct70 += int(iou >= .7)
        invalid += int(pred is None)
        iou_sum += iou
    return len(rows), correct50, correct70, invalid, iou_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/wedetect-ref-4b')
    parser.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', choices=('cuda', 'cuda:0'), default='cuda:0')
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
        parser.error('require num_shards >= 1 and 0 <= shard_id < num_shards')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', str(args.shard_id)))
    distributed = world_size > 1
    if args.num_shards != world_size:
        parser.error(f'--num-shards={args.num_shards} must match WORLD_SIZE={world_size}')
    if distributed:
        if not torch.cuda.is_available():
            parser.error('Distributed WeDetect RGB-T requires CUDA')
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend='nccl', timeout=timedelta(hours=24))
        args.shard_id = rank
        args.device = f'cuda:{local_rank}'
    args.output = args.output.resolve()

    lock = None
    if not args.check_only:
        args.output.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            lock = (args.output / '.evaluation.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'Output already in use: {args.output}') from error
    work_output = args.output / '.shards' / f'rank_{rank:02d}' if distributed else args.output
    work_output.mkdir(parents=True, exist_ok=True)

    integrity = json.loads((args.checkpoint / 'integrity_verified.json').read_text())
    if integrity.get('repo') != 'fushh7/WeDetect-Ref-4B' or integrity.get('revision') != REVISION:
        raise ValueError('Unexpected official WeDetect-Ref checkpoint revision')
    shard_names = set(json.loads((args.checkpoint / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not shard_names.issubset(integrity['sha256']):
        raise ValueError('Ref checkpoint integrity manifest is incomplete')
    if rank == 0 or not distributed:
        for name, expected in integrity['sha256'].items():
            if sha256(args.checkpoint / name) != expected:
                raise ValueError(f'WeDetect-Ref checkpoint SHA256 mismatch: {name}')
    base_uni = ROOT / 'checkpoints/wedetect-base-uni/wedetect_base_uni.pth'
    if (rank == 0 or not distributed) and sha256(base_uni) != BASE_UNI_SHA256:
        raise ValueError('WeDetect-Base-Uni checkpoint SHA256 mismatch')
    if rank == 0:
        print('Official WeDetect-Ref and Base-Uni checkpoint SHA256 checks passed', flush=True)

    code_files = [
        'scripts/evaluate_wedetect_rgbt.py', 'scripts/wedetect_rgbt_runtime.py',
        'scripts/wedetect_thermal_pixels.py', 'scripts/wedetect_protocol.py',
        'scripts/rexseek_resume.py', 'scripts/rgbt_empty_protocol.py', 'vendor/WeDetect/generate_proposal.py',
        'vendor/WeDetect/infer_wedetect_ref.py', 'vendor/WeDetect/vis.py',
        'vendor/WeDetect/wedetect_ref/models/qwen3vl_referring.py',
        'vendor/WeDetect/wedetect_ref/models/vision_process.py',
    ]
    settings = dict(
        method='WeDetect-Base-Uni + WeDetect-Ref-4B', revision=REVISION,
        checkpoint_integrity=integrity, base_uni_sha256=BASE_UNI_SHA256,
        official_code_revision='42c34c6742a22f26280bb0e59f95a701baee1a32',
        source_sha256={name: sha256(ROOT / name) for name in code_files},
        input_modality='RGB-T',
        fusion='same frozen weights encode RGB and original uint8 thermal channel0 repeated to 3 channels; raw elementwise feature sum at native visual branch outputs',
        fusion_points={
            'Base-Uni': 'four native ConvNeXt stage maps summed before unchanged neck/head; official 640x640 letterbox',
            'Ref-4B': 'Qwen3-VL final image tokens and all deep-stack features summed before native ROI/object/language consumers',
        },
        prompt=build_prompt('{expression}') + '; assistant proposal tokens are the official repeated <object> sequence',
        preprocessing='Base-Uni official 640x640 RGB letterbox and /255; Ref official process_vision_info image_patch_size=16 with 900-1600 visual tokens and processor do_resize=False, separately for RGB and repeated-channel T',
        proposals=dict(network='official WeDetect-Base-Uni', backbone='ConvNeXt-Base', num_prompts=256,
                       num_proposals=100, fusion='A+B before unchanged neck/head', cache='per paired RGB/T image'),
        precision='official BF16 Ref-4B; FP32 Base-Uni',
        inference='one native Ref forward; sigmoid candidate logits and CUDA torch.topk(k=1); no threshold or GT selection',
        thermal_conversion='stored uint8 first channel repeated to three channels; original dimensions; lossless PNG',
        runtime_versions={name: package_version(name) for name in
                          ('torch', 'torchvision', 'transformers', 'timm', 'accelerate')},
        data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
        record_limit=args.limit,
        metric='continuous float32 xyxy IoU; Acc@0.5 and Acc@0.7; invalid predictions count as failures',
    )
    protocol_file = args.output / 'protocol.json'
    saved_protocol = json.loads(protocol_file.read_text()) if protocol_file.exists() else {}
    from rgbt_empty_protocol import ensure_compatible
    execution = dict(execution_shards=args.num_shards,
                     execution_assignment='global_sample_index_mod_num_shards',
                     datasets=args.datasets, splits=args.splits)
    if rank == 0:
        ensure_compatible(protocol_file, {**settings, **execution}, resume=args.resume,
                          reset_empty=args.reset_empty_protocol)
    if distributed:
        torch.distributed.barrier()

    plans = []
    annotations = saved_protocol.get('annotations', {})
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            annotation_hash = sha256(annotation)
            if annotations.get(dataset, {}).get(split) not in (None, annotation_hash):
                raise ValueError(f'Annotation changed: {annotation}')
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_count = len(records)
            if args.limit is not None:
                records = records[:args.limit]
            for record in records:
                if not str(record[3]).strip():
                    raise ValueError(f'Invalid expression: {record[0]}')
                resolve_modality(args.data_root, 'rgb', record[0])
                resolve_modality(args.data_root, 'ir', record[0])
            indices = list(range(args.shard_id, len(records), args.num_shards))
            selected_records = [records[index] for index in indices]
            final = work_output / dataset / f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both final and partial predictions exist: {final}')
            stats = saved_stats(final if final.exists() else partial, selected_records,
                                args.data_root, not final.exists(), indices)
            if final.exists() and stats[0] != len(selected_records):
                raise ValueError(f'Incomplete final prediction file: {final}')
            plans.append((dataset, split, selected_records, indices, full_count, final, partial, stats))
            annotations.setdefault(dataset, {})[split] = annotation_hash
    print(f'Preflight passed: {len(plans)} splits, {sum(len(plan[2]) for plan in plans)} records, '
          f'shard={args.shard_id}/{args.num_shards}', flush=True)
    if args.check_only:
        return

    if rank == 0:
        atomic_json(protocol_file, dict(**settings, annotations=annotations,
                                        datasets=args.datasets, splits=args.splits,
                                        execution_shards=args.num_shards,
                                        execution_assignment='global_sample_index_mod_num_shards'))
    shard_protocol = work_output / 'protocol.json'
    shard_protocol_data = dict(**settings, annotations=annotations,
                               datasets=args.datasets, splits=args.splits,
                               execution_shards=args.num_shards,
                               execution_assignment='global_sample_index_mod_num_shards',
                               shard_id=args.shard_id)
    if distributed:
        ensure_compatible(shard_protocol, shard_protocol_data, resume=args.resume,
                          reset_empty=args.reset_empty_protocol)
    atomic_json(shard_protocol, shard_protocol_data)
    metrics_file = work_output / 'metrics.json'
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    runtime = None
    for dataset, split, records, indices, full_count, final, partial, stats in plans:
        count, correct50, correct70, invalid, iou_sum = stats
        resumed = count
        started = time.perf_counter()
        if not final.exists():
            if count < len(records) and runtime is None:
                from wedetect_rgbt_runtime import WeDetectRGBTRuntime
                import random
                import numpy as np
                random.seed(20); np.random.seed(20); torch.manual_seed(20); torch.cuda.manual_seed_all(20)
                runtime = WeDetectRGBTRuntime(args.checkpoint, work_output, args.device)
                started = time.perf_counter()
            partial.parent.mkdir(parents=True, exist_ok=True)
            with partial.open('a', encoding='utf-8') as stream:
                for index in range(count, len(records)):
                    record = records[index]
                    rgb, thermal, rgb_hash, thermal_hash = load_pair(args.data_root, record[0])
                    result = runtime(rgb, thermal, record[0], str(record[3]))
                    if (result.get('rgb_pixels_sha256') != rgb_hash or
                            result.get('thermal_pixels_sha256') != thermal_hash):
                        raise ValueError('Runtime RGB/T pixel hash disagrees with evaluator')
                    parsed = validate_selection(result)
                    gt, pred = gt_box(record), parsed['pred_xyxy']
                    iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                    row = {**result, **parsed}
                    row.update(dict(index=indices[index], filename=record[0], caption=str(record[3]),
                        input_phrase=str(record[3]), modality='RGB-T', fusion='F_RGB + F_T',
                        width=rgb.width, height=rgb.height, rgb_pixels_sha256=rgb_hash,
                        thermal_pixels_sha256=thermal_hash, gt_xyxy=gt, iou=iou))
                    append_row(stream, row)
                    count += 1
                    correct50 += int(iou >= .5); correct70 += int(iou >= .7)
                    invalid += int(pred is None); iou_sum += iou
                    if count % 20 == 0 or count == len(records):
                        print(f'{dataset}/{split} {count}/{len(records)} Acc50={100*correct50/count:.2f} '
                              f'Acc70={100*correct70/count:.2f} invalid={invalid} '
                              f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
                    if index == 0 and not (work_output / 'first_fusion_audit.json').exists():
                        atomic_json(work_output / 'first_fusion_audit.json', result['fusion_audit'])
            partial.replace(final)
        metrics.setdefault(dataset, {})[split] = dict(
            n=count, full_split_n=full_count, complete=count == full_count,
            correct50=correct50, correct70=correct70, invalid=invalid,
            acc50=correct50 / max(count, 1), acc70=correct70 / max(count, 1),
            mean_iou=iou_sum / max(count, 1),
            seconds=metrics.get(dataset, {}).get(split, {}).get('seconds', 0) + time.perf_counter() - started,
            resumed_records=resumed, annotation_sha256=annotations[dataset][split],
            prediction_file=str(final))
        atomic_json(metrics_file, metrics)
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        merged_metrics = {}
        for dataset, split, _, _, full_count, _, _, _ in plans:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            if args.limit is not None:
                records = records[:args.limit]
            rows = []
            seconds = 0.0
            for worker_rank in range(world_size):
                shard_root = args.output / '.shards' / f'rank_{worker_rank:02d}' if distributed else work_output
                shard_file = shard_root / dataset / f'{split}_predictions.jsonl'
                shard_rows = read_rows(shard_file)
                expected_indices = (list(range(worker_rank, len(records), world_size))
                                    if distributed else list(range(len(records))))
                if [row.get('index') for row in shard_rows] != expected_indices:
                    raise ValueError(f'Shard {worker_rank} has missing, duplicate, or reordered indices: {shard_file}')
                rows.extend(shard_rows)
                worker_metrics = shard_root / 'metrics.json'
                if worker_metrics.exists():
                    seconds += json.loads(worker_metrics.read_text()).get(dataset, {}).get(split, {}).get('seconds', 0.0)
            rows.sort(key=lambda row: row['index'])
            if [row['index'] for row in rows] != list(range(len(records))):
                raise ValueError(f'Merged split has incomplete or duplicate indices: {dataset}/{split}')
            final = args.output / dataset / f'{split}_predictions.jsonl'
            final.parent.mkdir(parents=True, exist_ok=True)
            merged_tmp = final.with_suffix('.jsonl.merge.tmp')
            with merged_tmp.open('w', encoding='utf-8') as stream:
                for row in rows:
                    append_row(stream, row)
            merged_tmp.replace(final)
            empty_partial = final.with_suffix('.jsonl.tmp')
            if empty_partial.exists() and empty_partial.stat().st_size == 0:
                empty_partial.unlink()
            correct50 = correct70 = invalid = 0
            iou_sum = 0.0
            for record, row in zip(records, rows):
                gt = gt_box(record)
                if row.get('gt_xyxy') != gt:
                    raise ValueError(f'Ground-truth mismatch after shard merge: {dataset}/{split}:{row["index"]}')
                parsed = validate_selection(row)
                pred = parsed['pred_xyxy']
                iou = box_iou_float32(pred, gt) if pred is not None else 0.0
                if not math.isclose(iou, row.get('iou', -1), abs_tol=1e-5):
                    raise ValueError(f'IoU mismatch after shard merge: {dataset}/{split}:{row["index"]}')
                correct50 += int(iou >= .5)
                correct70 += int(iou >= .7)
                invalid += int(pred is None)
                iou_sum += iou
            merged_metrics.setdefault(dataset, {})[split] = dict(
                n=len(rows), full_split_n=full_count, complete=len(rows) == full_count,
                correct50=correct50, correct70=correct70, invalid=invalid,
                acc50=correct50 / max(len(rows), 1), acc70=correct70 / max(len(rows), 1),
                mean_iou=iou_sum / max(len(rows), 1), seconds=seconds,
                execution_shards=world_size,
                assignment='global_sample_index_mod_num_shards', prediction_file=str(final))
        atomic_json(args.output / 'metrics.json', merged_metrics)
        for worker_rank in range(world_size):
            audit = args.output / '.shards' / f'rank_{worker_rank:02d}' / 'first_fusion_audit.json'
            if audit.is_file():
                atomic_json(args.output / 'first_fusion_audit.json', json.loads(audit.read_text()))
                break
        print(json.dumps(merged_metrics, ensure_ascii=False, indent=2), flush=True)

    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
