#!/usr/bin/env python3
"""VisCoT-13B RGB-T inference using a frozen CLIP/projector feature sum."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from datasets.rgbt_grounding import split_path
from rec_offline_alignment_policy import viscot_author_box, viscot_padded_gt
from realvlgr1_thermal_pixels import resolve_image as resolve_thermal
from rexseek_resume import append_row, atomic_json, read_rows
from verify_mllm_zero_shot import box_iou_float32
from viscot_thermal_pixels import thermal_png

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/viscot-13b-336'
CLIP = ROOT / 'checkpoints/clip-vit-large-patch14-336'
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REPO = 'deepcs233/VisCoT-13b-336'
REVISION = '39c0f3679494b99e606acec26eec82b089a504b0'
SOURCE_COMMIT = '83212ae474ab46b70048a6df6a386cff6589ff92'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_rgb(root, filename):
    source = root / 'rgbtvg/rgbtvg-images/all/rgb' / filename
    if source.is_file():
        return source
    if source.is_symlink():
        target = os.readlink(source)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(source)


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def verify_assets():
    model_manifest = json.loads((MODEL / 'integrity_verified.json').read_text())
    clip_manifest = json.loads((CLIP / 'integrity_verified.json').read_text())
    if (model_manifest.get('repo'), model_manifest.get('revision')) != (REPO, REVISION):
        raise ValueError('VisCoT checkpoint repo/revision differs from verified source')
    if (clip_manifest.get('repo'), clip_manifest.get('revision')) != (
            'openai/clip-vit-large-patch14-336', 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1'):
        raise ValueError('CLIP-336 checkpoint repo/revision differs from verified source')
    assets = {}
    for root, manifest, names in (
        (MODEL, model_manifest, ('pytorch_model-00001-of-00003.bin',
                                 'pytorch_model-00002-of-00003.bin',
                                 'pytorch_model-00003-of-00003.bin', 'tokenizer.model')),
        (CLIP, clip_manifest, ('pytorch_model.bin',))):
        for name in names:
            expected = manifest.get('sha256', {}).get(name)
            if not expected or sha256(root / name) != expected:
                raise ValueError(f'Checkpoint SHA256 mismatch: {root / name}')
            assets[str((root / name).relative_to(ROOT))] = expected
    return dict(model=model_manifest, clip=clip_manifest, asset_sha256=assets)


def make_plans(args):
    plans, annotations, unique = [], {}, {}
    for dataset in args.datasets:
        for split in args.splits:
            annotation = split_path(args.split_root, dataset, split)
            annotation_hash = sha256(annotation)
            records = torch.load(annotation, map_location='cpu', weights_only=False)
            full_count = len(records)
            selected = records[:args.limit] if args.limit else records
            for index, record in enumerate(selected):
                if len(record) < 4 or not str(record[3]).strip():
                    raise ValueError(f'Invalid REC annotation: {annotation}:{index}')
                filename = str(record[0])
                if filename not in unique:
                    rgb, thermal = resolve_rgb(args.data_root, filename), resolve_thermal(args.data_root, filename)
                    with Image.open(rgb) as image:
                        rgb_size = image.size
                    with Image.open(thermal) as image:
                        thermal_size, thermal_mode = image.size, image.mode
                    if rgb_size != thermal_size:
                        raise ValueError(f'RGB/T original geometry differs for {filename}: {rgb_size} vs {thermal_size}')
                    if thermal_mode not in ('L', 'RGB', 'RGBA'):
                        raise ValueError(f'Unsupported thermal mode {thermal_mode}: {filename}')
                    unique[filename] = (rgb, thermal, rgb_size, thermal_mode)
            annotations[f'{dataset}/{split}'] = annotation_hash
            plans.append(dict(dataset=dataset, split=split, records=selected,
                              full_count=full_count, annotation=annotation,
                              annotation_hash=annotation_hash))
    return plans, annotations, unique


def verify_rows(path, records, dataset, split, unique, indices=None):
    rows = read_rows(path, repair_tail=True) if path.exists() else []
    if len(rows) > len(records):
        raise ValueError(f'Too many saved rows: {path}')
    if indices is None:
        indices = range(len(records))
    for index, row, record in zip(indices, rows, records):
        filename, expression = str(record[0]), str(record[3])
        rgb_path, thermal_path, (width, height), _ = unique[filename]
        _, thermal_digest = thermal_png(thermal_path)
        expected = dict(dataset=dataset, split=split, index=index, filename=filename,
                        caption=expression, gt_xyxy=gt_box(record), input_modality='RGB+T',
                        thermal_rgb_sha256=thermal_digest)
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Saved identity mismatch: {path}:{index}')
        if (row.get('width'), row.get('height')) != (width, height):
            raise ValueError(f'Saved source geometry mismatch: {path}:{index}')
        parsed, padded = viscot_author_box(row.get('response', ''), width, height)
        if row.get('pred_xyxy') != parsed:
            raise ValueError(f'Saved author box decode differs: {path}:{index}')
        padded_gt = viscot_padded_gt(row['gt_xyxy'], width, height)
        if row.get('scoring_pred_xyxy') != padded or row.get('scoring_gt_xyxy') != padded_gt:
            raise ValueError(f'Saved square scoring geometry differs: {path}:{index}')
        task = f'Locate the region this sentence describes: {expression.strip().lower()}. Please provide the bounding box coordinates.'
        if row.get('prompt') != task:
            raise ValueError(f'Saved prompt differs: {path}:{index}')
        iou = float(box_iou_float32(padded, padded_gt)) if parsed is not None else 0.0
        if not math.isfinite(float(row.get('iou', float('nan')))) or abs(iou - row['iou']) > 1e-6:
            raise ValueError(f'Saved IoU differs: {path}:{index}')
        if row.get('fusion') != 'A+B' or not row.get('fusion_audit', {}).get('actual_decoder_inputs_exact'):
            raise ValueError(f'Missing fused decoder audit: {path}:{index}')
        with Image.open(rgb_path) as image:
            rgb_digest = hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()
        if row.get('rgb_pixels_sha256') != rgb_digest:
            raise ValueError(f'Saved RGB pixels differ: {path}:{index}')
    return rows


def summarize(rows, full_count):
    ious = [float(row['iou']) for row in rows]
    count = len(rows)
    return dict(n=count, full_split_n=full_count,
                correct50=sum(value >= .5 for value in ious),
                correct70=sum(value >= .7 for value in ious),
                invalid=sum(row['pred_xyxy'] is None for row in rows),
                acc50=sum(value >= .5 for value in ious) / max(count, 1),
                acc70=sum(value >= .7 for value in ious) / max(count, 1),
                mean_iou=sum(ious) / max(count, 1), complete=count == full_count)


def load_model(args):
    source = ROOT / 'vendor/Visual-CoT'
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f'Unexpected Visual-CoT source revision: {commit}')
    sys.path.insert(0, str(source))
    from llava.model.builder import load_pretrained_model
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
    from transformers import CLIPImageProcessor, CLIPVisionModel

    def load_local_clip(self, device_map=None):
        self.image_processor = CLIPImageProcessor.from_pretrained(str(CLIP))
        self.vision_tower = CLIPVisionModel.from_pretrained(str(CLIP))
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True

    CLIPVisionTower.load_model = load_local_clip
    tokenizer, model, image_processor, _ = load_pretrained_model(
        str(MODEL), None, 'llava-viscot-13b-336',
        device_map={'': str(args.device)})
    model.eval().requires_grad_(False)
    if model.config.mm_vision_select_layer != -2 or model.config.mm_vision_select_feature != 'patch':
        raise ValueError('Loaded VisCoT CLIP feature selection differs from official config')
    if model.config.mm_projector_type != 'mlp2x_gelu':
        raise ValueError('Loaded VisCoT projector differs from official config')
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError('Unresolved VisCoT checkpoint parameters')
    return tokenizer, model, image_processor, commit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--clip-model', type=Path, default=CLIP)
    parser.add_argument('--data-root', type=Path, default=DATA / 'image_data')
    parser.add_argument('--split-root', type=Path, default=DATA / 'ref_data_shuffled')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--expected-world-size', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.output.name == 'full' and args.limit is not None:
        parser.error('Limited diagnostic output cannot use a production full directory')
    args.output = args.output.resolve()
    if args.output.is_relative_to((ROOT / 'runs/custom_official_rgb').resolve()) or args.output.is_relative_to((ROOT / 'runs/custom_official_t').resolve()):
        raise ValueError('RGB-T results may not be written into RGB or T output roots')
    if args.model.resolve() != MODEL.resolve() or args.clip_model.resolve() != CLIP.resolve():
        raise ValueError('This evaluator is pinned to the locally verified VisCoT and CLIP checkpoints')

    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if not args.check_only and world != args.expected_world_size:
        raise ValueError(f'Expected {args.expected_world_size} ranks, got {world}')
    if world > 1:
        from datetime import timedelta
        torch.distributed.init_process_group('gloo', timeout=timedelta(hours=24))
    args.device = f'cuda:{local_rank}'
    if not args.check_only:
        torch.cuda.set_device(local_rank)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0 and not args.check_only:
        lock = (args.output / '.evaluation.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    payload = [None]
    if rank == 0:
        assets = verify_assets()
        plans, annotations, unique = make_plans(args)
        payload[0] = (assets, plans, annotations, unique)
        print(f'Preflight passed: {len(plans)} splits, {sum(len(p["records"]) for p in plans)} expressions, '
              f'{len(unique)} paired RGB/T images', flush=True)
    if world > 1:
        torch.distributed.broadcast_object_list(payload, src=0)
    assets, plans, annotations, unique = payload[0]
    if args.check_only:
        if world > 1:
            torch.distributed.destroy_process_group()
        return
    root_output = args.output
    source = ROOT / 'vendor/Visual-CoT'
    protocol = dict(
        model=REPO, model_revision=REVISION, clip_model='openai/clip-vit-large-patch14-336',
        clip_revision='ce19dc912ca5cd21c8a653c79e251e808ccabcd1', assets=assets,
        source_commit=SOURCE_COMMIT,
        author_source_sha256={name: sha256(source / name) for name in
                              ('llava/model/llava_arch.py',
                               'llava/model/multimodal_encoder/clip_encoder.py',
                               'llava/model/language_model/llava_llama.py',
                               'llava/conversation.py', 'llava/mm_utils.py')},
        evaluator_sources={name: sha256(ROOT / name) for name in
                           ('scripts/evaluate_viscot_rgbt_zenith.py',
                            'scripts/viscot_rgbt_runtime_zenith.py',
                            'scripts/evaluate_viscot.py',
                            'scripts/viscot_thermal_pixels.py',
                            'scripts/realvlgr1_thermal_pixels.py',
                            'scripts/custom_tasks/viscot_rgbt_zenith.sh',
                            'scripts/viscot_rgbt_bootstrap.py',
                            'scripts/rec_offline_alignment_policy.py',
                            'scripts/custom_tasks/common.sh', 'datasets/rgbt_grounding.py')},
        python=sys.version, torch=torch.__version__, transformers=importlib.metadata.version('transformers'),
        input_modality='RGB+T', thermal_policy='original uint8 thermal channel 0 repeated to RGB; lossless PNG; no resize before author processor',
        image_processor='official CLIP-336 square-pad; processor applied independently to original RGB and repeated-channel T',
        prompt='Locate the region this sentence describes: {str(expression).strip().lower()}. Please provide the bounding box coordinates.',
        conversation='official vendored vicuna_v1 single user turn with image token then prompt',
        vision='same frozen CLIP ViT-L/14@336; hidden_states[-2], patch tokens without CLS; full 24x24 grid',
        projector='same frozen native two-layer GELU projector independently on RGB and T projected token sequences',
        fusion='raw elementwise projected F_RGB + F_T before native LLaVA image-token insertion; no average or new parameters',
        output='author whole-string comma-space float conversion; no regex search; no clipping; inverse integer center padding',
        scoring_space='official square-padded original-resolution canvas',
        world_size=world, partition='original sample index modulo world_size in every split',
        generation=dict(precision='BF16', do_sample=False, temperature=0, num_beams=1,
                       max_new_tokens=128, use_cache=True),
        gt='original int xywh converted to xyxy; float32 continuous IoU thresholds 0.5/0.7',
        invalid='missing/degenerate prediction is a miss; inference error aborts',
        datasets=args.datasets, splits=args.splits, record_limit=args.limit,
        data_root=str(args.data_root.resolve()), annotations=annotations,
        scope='project frozen-weight RGB-T adaptation; not author-native RGB-T')
    protocol_path = root_output / 'protocol.json'
    if rank == 0:
        if protocol_path.exists():
            previous = json.loads(protocol_path.read_text())
            if previous != protocol:
                differing = sorted(k for k in set(previous) | set(protocol) if previous.get(k) != protocol.get(k))
                raise ValueError('Protocol mismatch: ' + ', '.join(differing))
        elif any(root_output.rglob('*_predictions.jsonl*')):
            raise ValueError('Prediction rows exist without protocol.json')
        else:
            atomic_json(protocol_path, protocol)
    if world > 1:
        torch.distributed.barrier()
    args.output = root_output / '.shards' / f'rank_{rank:02d}'
    args.output.mkdir(parents=True, exist_ok=True)
    rank_lock = (args.output / '.evaluation.lock').open('a')
    fcntl.flock(rank_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    metrics_path = args.output / 'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    tokenizer = model = image_processor = runtime = commit = None
    start_all = time.perf_counter()
    for plan in plans:
        dataset, split = plan['dataset'], plan['split']
        indices = list(range(rank, len(plan['records']), world))
        records = [plan['records'][i] for i in indices]
        final = args.output / dataset / f'{split}_predictions.jsonl'
        partial = final.with_suffix('.jsonl.tmp')
        if final.exists() and partial.exists():
            raise ValueError(f'Both final and partial prediction files exist: {final}')
        path = final if final.exists() else partial
        rows = verify_rows(path, records, dataset, split, unique, indices)
        if final.exists() and len(rows) != len(records):
            raise ValueError(f'Incomplete final predictions: {final}')
        print(f'{dataset}/{split}: resuming {len(rows)}/{len(records)}', flush=True)
        if len(rows) < len(records):
            if runtime is None:
                tokenizer, model, image_processor, commit = load_model(args)
                from viscot_rgbt_runtime_zenith import Runtime
                runtime = Runtime(tokenizer, model, image_processor, args.device)
                atomic_json(args.output / 'model_runtime.json', dict(
                    parameters=sum(parameter.numel() for parameter in model.parameters()),
                    trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                    first_parameter_dtype=str(next(model.parameters()).dtype),
                    vision_dtype=str(model.get_vision_tower().dtype),
                    vision=type(model.get_vision_tower().vision_tower).__name__,
                    projector=type(model.get_model().mm_projector).__name__,
                    device=args.device, source_commit=commit, rank=rank, world_size=world))
                print('VisCoT RGB-T loaded: frozen CLIP336/projector A+B before native image insertion; author whole-string/no-clip scoring', flush=True)
            final.parent.mkdir(parents=True, exist_ok=True)
            with partial.open('a', encoding='utf-8') as stream:
                for index in range(len(rows), len(records)):
                    record = records[index]
                    filename, expression = str(record[0]), str(record[3])
                    rgb_path, thermal_path, (width, height), thermal_mode = unique[filename]
                    thermal_image_path, thermal_digest = thermal_png(thermal_path)
                    with Image.open(thermal_image_path) as image:
                        thermal_array = np.asarray(image.convert('RGB')).copy()
                    torch.cuda.synchronize(args.device)
                    started = time.perf_counter()
                    result = runtime(rgb_path, thermal_array, expression)
                    torch.cuda.synchronize(args.device)
                    inference_seconds = time.perf_counter() - started
                    if (result['width'], result['height']) != (width, height):
                        raise ValueError('Inference output geometry differs from paired RGB/T original size')
                    pred, target = result['pred_xyxy'], gt_box(record)
                    padded_gt = viscot_padded_gt(target, width, height)
                    iou = float(box_iou_float32(result['scoring_pred_xyxy'], padded_gt)) if pred is not None else 0.0
                    with Image.open(rgb_path) as image:
                        rgb_digest = hashlib.sha256(np.asarray(image.convert('RGB')).tobytes()).hexdigest()
                    row = dict(dataset=dataset, split=split, index=indices[index], rank=rank,
                               filename=filename, caption=expression, gt_xyxy=target,
                               input_modality='RGB+T', rgb_pixels_sha256=rgb_digest,
                               thermal_rgb_sha256=thermal_digest, thermal_mode=thermal_mode,
                               scoring_gt_xyxy=padded_gt,
                               scoring_space='official square-padded original-resolution canvas',
                               iou=iou, inference_seconds=inference_seconds, **result)
                    append_row(stream, row)
                    rows.append(row)
                    if len(rows) == 1:
                        atomic_json(args.output / 'first_fusion_audit.json', result['fusion_audit'])
                    if len(rows) == 1 or len(rows) % 20 == 0 or len(rows) == len(records):
                        print(f'[GPU{rank}] {dataset}/{split} {len(rows)}/{len(records)} global_index={indices[index]} '
                              f'Acc50={100*sum(float(r["iou"]) >= .5 for r in rows)/len(rows):.2f} '
                              f'Acc70={100*sum(float(r["iou"]) >= .7 for r in rows)/len(rows):.2f} '
                              f'invalid={sum(r["pred_xyxy"] is None for r in rows)} '
                              f'elapsed={time.perf_counter()-start_all:.1f}s', flush=True)
            partial.replace(final)
        elif not final.exists():
            final.parent.mkdir(parents=True, exist_ok=True)
            if partial.exists():
                partial.replace(final)
            else:
                final.touch()
        metrics.setdefault(dataset, {})[split] = summarize(rows, plan['full_count']) | {
            'annotation_sha256': plan['annotation_hash'], 'prediction_file': str(final)}
        atomic_json(metrics_path, metrics)
    if world > 1:
        torch.distributed.barrier()
    if rank == 0:
        merged_metrics = {}
        for plan in plans:
            dataset, split, records = plan['dataset'], plan['split'], plan['records']
            merged = []
            for shard in range(world):
                indices = list(range(shard, len(records), world))
                path = root_output / '.shards' / f'rank_{shard:02d}' / dataset / f'{split}_predictions.jsonl'
                shard_rows = verify_rows(path, [records[i] for i in indices], dataset, split, unique, indices)
                if len(shard_rows) != len(indices):
                    raise ValueError(f'Incomplete shard: {path}')
                merged.extend(shard_rows)
            merged.sort(key=lambda row: row['index'])
            if [row['index'] for row in merged] != list(range(len(records))):
                raise ValueError(f'Duplicate or missing global indices: {dataset}/{split}')
            final = root_output / dataset / f'{split}_predictions.jsonl'
            final.parent.mkdir(parents=True, exist_ok=True)
            temporary = final.with_suffix('.jsonl.tmp')
            with temporary.open('w', encoding='utf-8') as stream:
                for row in merged:
                    append_row(stream, row)
            temporary.replace(final)
            merged_metrics.setdefault(dataset, {})[split] = summarize(merged, plan['full_count']) | {
                'prediction_file': str(final), 'annotation_sha256': plan['annotation_hash']}
        atomic_json(root_output / 'metrics.json', merged_metrics)
        atomic_json(root_output / 'complete.json', dict(
            complete=all(x['complete'] for g in merged_metrics.values() for x in g.values()),
            selected_records_complete=True,
            records=sum(x['n'] for g in merged_metrics.values() for x in g.values()),
            actual_gpu_count=world, protocol_sha256=sha256(protocol_path)))
        print(json.dumps(merged_metrics, indent=2), flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
