#!/usr/bin/env python3
"""VisionLLMv2 official REC forward on GroundBench thermal-only expressions."""
import argparse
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
sys.path[:0] = [str(SOURCE), str(ROOT)]

import torch
from transformers import AutoTokenizer, CLIPImageProcessor
from datasets.rgbt_grounding import split_path
from verify_mllm_zero_shot import box_iou_float32
from visionllmv2_thermal_pixels import resolve_image, thermal_png

DATA = Path('../dataset_and_pretrain_model/datasets/VG')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
SPLITS = ('train', 'val', 'test', 'testA', 'testB', 'testC')
REVISION = 'd8f7d65a38b6ba68d0317b6bfdd54ef210a70650'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n')
    temp.replace(path)


def gt_box(rec):
    x, y, w, h = map(int, rec[2])
    return [x, y, x+w, y+h]


def inspect_saved(path, records):
    n = c50 = c70 = invalid = 0
    iou_sum = 0.
    if path.exists():
        for line in path.open():
            row = json.loads(line)
            if n >= len(records):
                raise ValueError(f'Too many records: {path}')
            rec = records[n]
            if any(row.get(k) != v for k, v in dict(index=n, filename=rec[0], caption=str(rec[3]), gt_xyxy=gt_box(rec)).items()):
                raise ValueError(f'Annotation mismatch: {path}:{n}')
            if row['query_probabilities'][row['selected_query']] != max(row['query_probabilities']):
                raise ValueError(f'Query selection mismatch: {path}:{n}')
            pred = row['pred_xyxy']
            iou = box_iou_float32(pred, row['gt_xyxy']) if pred is not None else 0.
            if abs(iou-row['iou']) > 1e-5:
                raise ValueError(f'IoU mismatch: {path}:{n}')
            n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
            invalid += int(pred is None); iou_sum += iou
    return n, c50, c70, invalid, iou_sum


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/visionllmv2')
    ap.add_argument('--data-root', type=Path, default=DATA/'image_data')
    ap.add_argument('--split-root', type=Path, default=DATA/'ref_data_shuffled')
    ap.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    ap.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    if args.limit is not None and args.limit <= 0:
        ap.error('--limit must be positive')
    args.output = args.output.resolve()
    nonempty = args.output.exists() and any(args.output.iterdir())
    if nonempty and not args.resume:
        raise FileExistsError(f'Output exists: {args.output}; use --resume')
    integrity = json.loads((args.checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != 'OpenGVLab/VisionLLMv2' or integrity.get('revision') != REVISION:
        raise ValueError('Unexpected checkpoint provenance')
    index = json.loads((args.checkpoint/'pytorch_model.bin.index.json').read_text())
    if not set(index['weight_map'].values()).issubset(integrity['sha256']):
        raise ValueError('Checkpoint shard checksums incomplete')
    old_path = args.output/'protocol.json'
    old = json.loads(old_path.read_text()) if old_path.exists() else {}
    settings = dict(model='OpenGVLab/VisionLLMv2', weight_revision=REVISION,
        checkpoint_integrity=integrity, rgb_only=False, input_modality='thermal', thermal_conversion='original uint8 first channel repeated three times; lossless PNG; no external resize', data_root=str(args.data_root.resolve()), split_root=str(args.split_root.resolve()), target_dataset_training=False,
        source_revision='148cc93b7228e7ea216109636b49ada1ee850a5f', record_limit=args.limit,
        evaluator_sha256=sha256(Path(__file__)), protocol_sha256=sha256(ROOT/'scripts/visionllmv2_protocol.py'),
        model_source_sha256=sha256(SOURCE/'visionllmv2/model/modeling_visionllmv2.py'),
        detection_source_sha256=sha256(SOURCE/'visionllmv2/model/grounding_dino/modeling_ov_grounding_dino_mask_dn.py'),
        official_dataset_sha256=sha256(SOURCE/'visionllmv2/datasets/refcoco_llava.py'),
        official_postprocessor_sha256=sha256(SOURCE/'visionllmv2/eval/eval_det.py'),
        precision='official BF16, no quantization',
        preprocessing='official anyres dynamic_preprocess(image_size=336,max_num=4) + CLIPImageProcessor; detection mmcv imrescale((1333,800)), ImageNet normalize, divisor=1; model pads to32',
        forward='official RefCocoLlavaDataset test question + fixed Yes,it is [GRD][EMB]... template; forward only, no GT and no autoregressive generation',
        selection='official post_process_det_gdino(num_classes=1, topk=1, threshold=0)',
        omitted_tools=['unipose','stable_diffusion','instruct_pix2pix'],
        metrics='float32 IoU >=0.5/0.7; invalid boxes count as misses; runtime errors abort')
    if nonempty:
        for key, value in settings.items():
            if old.get(key) != value:
                raise ValueError(f'Incompatible resume protocol: {key}')
    plans = []
    for dataset in args.datasets:
        for split in args.splits:
            ann = split_path(args.split_root, dataset, split)
            ann_hash = sha256(ann)
            prior_hash = old.get('annotations', {}).get(dataset, {}).get(split)
            if prior_hash and prior_hash != ann_hash:
                raise ValueError(f'Annotation changed: {ann}')
            records = torch.load(ann, map_location='cpu', weights_only=False)
            full_n = len(records)
            if args.limit:
                records = records[:args.limit]
            for rec in records:
                if not str(rec[3]).strip():
                    raise ValueError(f'Empty expression: {ann}')
                resolve_image(args.data_root, rec[0])
            final = args.output/dataset/f'{split}_predictions.jsonl'
            partial = final.with_suffix('.jsonl.tmp')
            if final.exists() and partial.exists():
                raise ValueError(f'Both final and partial exist: {final}')
            stats = inspect_saved(final if final.exists() else partial, records)
            if final.exists() and stats[0] != len(records):
                raise ValueError(f'Incomplete final file: {final}')
            plans.append((dataset, split, records, full_n, final, partial, stats, ann_hash))
    print(f'Preflight passed: {len(plans)} splits, {sum(len(p[2]) for p in plans)} records', flush=True)
    if args.check_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(**settings, annotations=old.get('annotations', {}),
        runtime_versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','mmcv','timm','peft')})
    for dataset, split, *rest in plans:
        protocol['annotations'].setdefault(dataset, {})[split] = rest[-1]
    atomic(old_path, protocol)
    metrics_path = args.output/'metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    model = None
    for dataset, split, records, full_n, final, partial, stats, ann_hash in plans:
        n, c50, c70, invalid, iou_sum = stats
        saved, started = n, time.perf_counter()
        if not final.exists():
            if model is None:
                from visionllmv2.model.configuration_visionllmv2 import VisionLLMv2Config
                from visionllmv2.model.modeling_visionllmv2 import VisionLLMv2Model
                from visionllmv2.util.misc import dict_to_cuda
                from visionllmv2_protocol import prepare_inputs, select_box, official_postprocessor
                cfg_data = json.loads((args.checkpoint/'config.json').read_text())
                cfg_data.update(use_unipose=False, use_sd=False, use_ip2p=False)
                cfg = VisionLLMv2Config(**cfg_data)
                cfg.pretrained_vl_bridge = None
                cfg.llm_config._flash_attn_2_enabled = True
                model, loading = VisionLLMv2Model.from_pretrained(args.checkpoint, config=cfg,
                    torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True,
                    output_loading_info=True)
                if loading['missing_keys'] or loading['mismatched_keys'] or loading['error_msgs']:
                    raise ValueError(f'Incomplete active model weights: {loading}')
                allowed = ('unipose.', 'sd.', 'ip2p.')
                unexpected = [k for k in loading['unexpected_keys'] if not k.startswith(allowed)]
                if unexpected:
                    raise ValueError(f'Unexpected active checkpoint keys: {unexpected}')
                atomic(args.output/'loading_audit.json', loading)
                tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True,
                    use_fast=False, model_max_length=4096, padding_side='right', add_eos_token=False)
                processor = CLIPImageProcessor.from_pretrained(args.checkpoint, local_files_only=True)
                model.init_special_token_ids(tokenizer)
                model = model.cuda().eval()
                postprocess = official_postprocessor()
                atomic(args.output/'model_runtime.json', dict(parameters=sum(p.numel() for p in model.parameters()),
                    dtype=str(next(model.parameters()).dtype), image_processor=processor.to_dict(),
                    num_embs=model.num_embs, grounding_config=cfg.gdino_config.to_dict()))
                started = time.perf_counter()
            partial.parent.mkdir(parents=True, exist_ok=True)
            with partial.open('a', encoding='utf-8') as stream:
                for i in range(saved, len(records)):
                    rec = records[i]
                    thermal_image, thermal_hash = thermal_png(resolve_image(args.data_root, rec[0]))
                    batch, geometry = prepare_inputs(thermal_image,
                        str(rec[3]), tokenizer, processor, model.num_embs)
                    if not (args.output/'first_input_geometry.json').exists():
                        atomic(args.output/'first_input_geometry.json', geometry)
                    with torch.inference_mode():
                        out = model(**dict_to_cuda(batch), return_dict=True)
                    width, height = geometry['original_size']
                    result = select_box(out, width, height, postprocess)
                    gt = gt_box(rec)
                    iou = box_iou_float32(result['pred_xyxy'], gt) if result['pred_xyxy'] is not None else 0.
                    n += 1; c50 += int(iou >= .5); c70 += int(iou >= .7)
                    invalid += int(result['pred_xyxy'] is None); iou_sum += iou
                    stream.write(json.dumps(dict(index=i, filename=rec[0], caption=str(rec[3]),
                        width=width, height=height, thermal_rgb_sha256=thermal_hash, gt_xyxy=gt, iou=iou, **result), ensure_ascii=False)+'\n')
                    stream.flush()
                    if n % 20 == 0 or n == len(records):
                        os.fsync(stream.fileno())
                        print(f'{dataset}/{split} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
                    del out, batch
            partial.replace(final)
        metrics.setdefault(dataset, {})[split] = dict(n=n, full_split_n=full_n, correct50=c50, correct70=c70,
            invalid=invalid, acc50=c50/max(n,1), acc70=c70/max(n,1), mean_iou=iou_sum/max(n,1),
            annotation_sha256=ann_hash, prediction_file=str(final), seconds=time.perf_counter()-started)
        atomic(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
