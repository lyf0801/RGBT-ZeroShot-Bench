#!/usr/bin/env python3
"""Resumable Youtu-VL RGB-T zero-shot REC evaluation."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import time
import os
from datetime import timedelta
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'scripts'))
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from youtuvl_integrity_zenith import REPO as MODEL_REPO, REVISION as MODEL_REVISION, verify
from youtuvl_thermal_pixels import resolve_image as resolve_thermal, thermal_png
from rgbt_empty_protocol import ensure_compatible

DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')


def resolve_rgb(data_root, filename):
    path = data_root / 'rgbtvg/rgbtvg-images/all/rgb' / filename
    if path.is_file():
        return path
    if path.is_symlink():
        import os
        old = os.readlink(path)
        prefix = '../../'
        if old.startswith(prefix):
            relocated = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1]))) / old[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'checkpoints/youtu-vl-4b-instruct')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--reset-empty-protocol', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    torch.manual_seed(2026)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world != args.num_shards or not 0 <= rank < world:
        parser.error('num-shards must equal WORLD_SIZE and rank must be valid')
    distributed = world > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        args.device = f'cuda:{local_rank}'
        torch.distributed.init_process_group('nccl', device_id=torch.device(args.device),
                                             timeout=timedelta(hours=24))
    integrity = verify(args.model, ROOT) if rank == 0 else None
    if distributed:
        payload = [integrity]
        torch.distributed.broadcast_object_list(payload, src=0)
        integrity = payload[0]
    pairs = {}
    plans, annotation_hashes = [], {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for record in records:
                rgb = resolve_rgb(args.data_root, record[0])
                thermal = resolve_thermal(args.data_root, record[0])
                if not rgb.is_file() or not thermal.is_file():
                    raise FileNotFoundError((rgb, thermal))
                pairs[str(record[0])] = (rgb, thermal)
                if not str(record[3]).strip():
                    raise ValueError(f'Empty referring expression in {annotation}')
            annotation_hashes[f'{dataset}/{split}'] = sha256(annotation)
            plans.append((dataset, split, records, full_n))
    if rank == 0:
        for name, (rgb, thermal) in pairs.items():
            with Image.open(rgb) as ri, Image.open(thermal) as ti:
                if ri.size != ti.size:
                    raise ValueError(f'RGB/T dimensions differ for {name}: {ri.size} vs {ti.size}')
    if distributed:
        torch.distributed.barrier()
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records', flush=True)
    if args.check_only:
        if distributed:
            torch.distributed.destroy_process_group()
        return

    args.output.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0:
        lock = (args.output / '.evaluation.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if distributed:
        torch.distributed.barrier()
    work_output = args.output / '.shards' / f'rank_{rank:02d}' if distributed else args.output
    work_output.mkdir(parents=True, exist_ok=True)
    from youtuvl_rgbt_runtime import PROMPT, parse_boxes
    runtime_path = ROOT / 'scripts/youtuvl_rgbt_runtime.py'
    settings = dict(model=MODEL_REPO, model_revision=MODEL_REVISION, integrity=integrity,
        author_inference_source='configs/references/youtuvl/demo.py',
        author_source_sha256=sha256(ROOT / 'configs/references/youtuvl/demo.py'),
        category='general grounding-capable MLLM; 2026 Youtu-VL-4B-Instruct',
        modality='original RGB and thermal first channel repeated3; no GT input',
        fusion='same frozen SigLIP2 vision tower and native VLPatchMerger independently encode both images; elementwise RGB+T merged visual tokens before the original language image-token scatter; no added parameters',
        thermal_conversion='stored uint8 first channel repeated three times; original dimensions; lossless atomic PNG',
        thermal_pixels_sha256=sha256(ROOT / 'scripts/youtuvl_thermal_pixels.py'),
        data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()),
        preprocessing='official checkpoint AutoProcessor independently applied to RGB and repeated-three-channel T; no external resize/padding; processor token IDs and spatial_shapes must match',
        prompt=PROMPT,
        decoding=dict(dtype='bfloat16', attention='flash_attention_2', do_sample=False, max_new_tokens=4096,
                      temperature=0.1, top_p=0.001, repetition_penalty=1.05,
                      img_input='original RGB path for native source-size coordinate recovery', use_crf=True),
        selection='first native <box><x_i><y_j><x_k><y_l></box>; official generate(img_input=...) maps coordinates to original pixels; no second scaling or GT selection',
        parser_boundary='Exact official demo box grammar; first-box selection is the single-target benchmark policy; direct box branch only',
        versions={name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'transformers', 'accelerate', 'safetensors', 'Pillow')},
        datasets=args.datasets, splits=args.splits, annotations=annotation_hashes,
        evaluator_sha256=sha256(Path(__file__).resolve()), runtime_sha256=sha256(runtime_path),
        limit=args.limit, seed=2026, execution_shards=world,
        assignment='original_split_sample_index_mod_world_size',
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in
            (ROOT/'scripts/youtuvl_rgbt_bootstrap_zenith.py', ROOT/'scripts/youtuvl_runtime_zenith.py',
             ROOT/'scripts/youtuvl_integrity_zenith.py', ROOT/'scripts/rgbt_empty_protocol.py')},
        metric='continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7')
    protocol_path = args.output / 'protocol.json'
    if rank == 0:
        ensure_compatible(protocol_path, settings, resume=args.resume,
                          reset_empty=args.reset_empty_protocol)
        atomic_json(protocol_path, settings)
    if distributed:
        torch.distributed.barrier()
        shard_settings = {**settings, 'rank': rank}
        ensure_compatible(work_output/'protocol.json', shard_settings, resume=args.resume,
                          reset_empty=args.reset_empty_protocol)
        atomic_json(work_output/'protocol.json', shard_settings)

    runtime = None
    metrics_path = work_output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for dataset, split, all_records, full_n in plans:
        indices = list(range(rank, len(all_records), world))
        records = [all_records[i] for i in indices]
        pred_path = work_output / dataset / f'{split}_predictions.jsonl'
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        cached = read_rows(pred_path, repair_tail=True)
        if len(cached) > len(records):
            raise ValueError(f'Too many cached predictions in {pred_path}')
        n = c50 = c70 = invalid = multiple = 0
        iou_sum = 0.0
        for offset, row in enumerate(cached):
            i = indices[offset]
            rec = records[offset]
            gt = gt_box(rec)
            if row.get('index') != i or row.get('filename') != rec[0] or row.get('caption') != str(rec[3]) or row.get('gt_xyxy') != gt:
                raise ValueError(f'Resume identity mismatch at {pred_path}:{i}')
            parsed = parse_boxes(row.get('response', ''))
            if any(row.get(key) != value for key, value in parsed.items()) or not row.get('thermal_pixel_sha256'):
                raise ValueError(f'Saved prediction does not match current parser/protocol: {pred_path}:{i}')
            if row.get('query') != PROMPT.format(expression=str(rec[3])):
                raise ValueError(f'Resume prompt mismatch: {pred_path}:{i}')
            pred = row.get('pred_xyxy')
            iou = box_iou_float32(pred, gt) if pred else 0.0
            if abs(iou-row.get('iou', -1)) > 1e-5:
                raise ValueError(f'Resume IoU mismatch: {pred_path}:{i}')
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); multiple += int(len(row.get('candidate_boxes', [])) > 1); iou_sum += iou
        if n < len(records) and runtime is None:
            from youtuvl_rgbt_runtime import Runtime
            runtime = Runtime(args.model, args.device, ROOT)
            atomic_json(work_output / 'loading_info.json', runtime.loading)
            print('Strict Youtu-VL checkpoint loading passed; RGB/T fusion hook installed', flush=True)
        print(f'[GPU{local_rank}] {dataset}/{split}: resuming {n}/{len(records)}', flush=True)
        started = time.perf_counter()
        with pred_path.open('a', encoding='utf-8') as stream:
            for offset in range(n, len(records)):
                i = indices[offset]
                rec = records[offset]
                rgb_path = resolve_rgb(args.data_root, rec[0])
                thermal_source = resolve_thermal(args.data_root, rec[0])
                thermal_path, thermal_digest = thermal_png(thermal_source)
                result = runtime(rgb_path, thermal_path, str(rec[3]), thermal_digest)
                if result.get('thermal_pixel_sha256') != thermal_digest:
                    raise ValueError('Runtime thermal pixel digest differs from the evaluated image')
                with Image.open(rgb_path) as image:
                    width, height = image.size
                gt = gt_box(rec)
                iou = box_iou_float32(result['pred_xyxy'], gt) if result['pred_xyxy'] else 0.0
                append_row(stream, dict(index=i, filename=rec[0], caption=str(rec[3]), width=width,
                    height=height, gt_xyxy=gt, iou=iou, **result))
                if n == 0:
                    atomic_json(work_output/'first_fusion_audit.json', result['fusion_audit'])
                n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                invalid += int(result['pred_xyxy'] is None); multiple += int(len(result['candidate_boxes']) > 1); iou_sum += iou
                if n == 1 or n % 20 == 0 or n == len(records):
                    print(f'[GPU{local_rank}] {dataset}/{split} {n}/{len(records)} global_index={i} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n == full_n,
            correct50=c50, correct70=c70, invalid=invalid, resumed_records=len(cached),
            multiple_box_responses=multiple, acc50=c50/max(n, 1), acc70=c70/max(n, 1),
            mean_iou=iou_sum/max(n, 1), prediction_file=str(pred_path))
        atomic_json(metrics_path, metrics)
    if distributed:
        torch.distributed.barrier()
    if rank == 0:
        merged = {}
        for dataset, split, records, full_n in plans:
            rows = []
            for worker in range(world):
                folder = args.output/'.shards'/f'rank_{worker:02d}' if distributed else work_output
                part = read_rows(folder/dataset/f'{split}_predictions.jsonl')
                if [r.get('index') for r in part] != list(range(worker, len(records), world)):
                    raise ValueError(f'Incorrect/missing/duplicate shard indices: {dataset}/{split}, rank={worker}')
                rows.extend(part)
            rows.sort(key=lambda row: row['index'])
            if [r['index'] for r in rows] != list(range(len(records))):
                raise ValueError(f'Incomplete merged predictions: {dataset}/{split}')
            c50 = c70 = invalid = multiple = 0
            total_iou = 0.0
            for i, (rec, row) in enumerate(zip(records, rows)):
                gt = gt_box(rec)
                if (row.get('filename') != rec[0] or row.get('caption') != str(rec[3])
                        or row.get('gt_xyxy') != gt
                        or row.get('query') != PROMPT.format(expression=str(rec[3]))):
                    raise ValueError(f'Merged annotation/prompt mismatch: {dataset}/{split}:{i}')
                parsed = parse_boxes(row.get('response', ''))
                if any(row.get(k) != v for k, v in parsed.items()) or not row.get('thermal_pixel_sha256'):
                    raise ValueError(f'Merged box/pixel provenance mismatch: {dataset}/{split}:{i}')
                pred = row['pred_xyxy']
                iou = box_iou_float32(pred, gt) if pred else 0.0
                if abs(iou-row.get('iou', -1)) > 1e-5:
                    raise ValueError(f'Merged IoU mismatch: {dataset}/{split}:{i}')
                c50 += int(iou >= .5); c70 += int(iou >= .7); invalid += int(pred is None)
                multiple += int(len(row.get('candidate_boxes', [])) > 1); total_iou += iou
            dest = args.output/dataset/f'{split}_predictions.jsonl'
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix('.jsonl.merge.tmp')
            with temp.open('w', encoding='utf-8') as stream:
                for row in rows:
                    append_row(stream, row)
            temp.replace(dest)
            n = len(rows)
            merged.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, complete=n==full_n,
                correct50=c50, correct70=c70, invalid=invalid, multiple_box_responses=multiple,
                acc50=c50/max(n,1), acc70=c70/max(n,1), mean_iou=total_iou/max(n,1),
                prediction_file=str(dest))
        atomic_json(args.output/'metrics.json', merged)
        atomic_json(args.output/'complete.json', dict(
            complete=all(m['complete'] for d in merged.values() for m in d.values()),
            records=sum(m['n'] for d in merged.values() for m in d.values()), actual_gpu_count=world))
        print('Youtu-VL RGB-T selected splits merged and verified', flush=True)
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
