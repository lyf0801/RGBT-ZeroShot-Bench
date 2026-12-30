#!/usr/bin/env python3
"""Measure official MM-Grounding-DINO Swin-L RGB efficiency on FLIR/test."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'adapters/mmgdino'
sys.path[:0] = [str(ROOT / 'vendor/mmgdino-runtime'), str(SOURCE), str(ROOT / 'scripts'), str(ROOT)]
import torch
from PIL import Image
from mmcv.transforms import Compose
from mmengine.config import Config
from mmdet.apis import init_detector
from mmdet.utils import get_test_pipeline_cfg
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, timing_summary, atomic_json
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
CHECKPOINT = ROOT / 'checkpoints/grounding_dino_swin-l_pretrain_obj365_goldg-34dcdc53.pth'
CONFIG = SOURCE / 'configs/mm_grounding_dino/grounding_dino_swin-l_pretrain_obj365_goldg.py'
LANGUAGE = ROOT / 'checkpoints/bert-base-uncased'
HISTORY = ROOT / 'runs/custom_official_rgb/mmgdino_swin_l/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
TASK = 'official MM-GDINO REC pipeline: tokens_positive=-1, custom_entities=False'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


def image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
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


def clip_box(box, width, height):
    if box is None or len(box) != 4:
        return None
    values = [float(x) for x in box]
    if not all(math.isfinite(x) for x in values):
        return None
    values = [min(max(x, 0.0), float(width if i % 2 == 0 else height))
              for i, x in enumerate(values)]
    return values if values[2] > values[0] and values[3] > values[1] else None


def profile_ops(trace):
    counted, other, omitted = Counter(), Counter(), Counter()
    for event in trace.key_averages():
        flops = int(getattr(event, 'flops', 0) or 0)
        if flops and event.key in MAC_OPERATORS:
            counted[event.key] += flops
        elif flops:
            other[event.key] += flops
        else:
            omitted[event.key] += int(event.count)
    macs = sum(counted.values()) / 2
    return dict(status='partial' if macs else 'no_supported_mac_estimate',
                gmacs=macs / 1e9 if macs else None, gflops=2 * macs / 1e9 if macs else None,
                counted_mac_operators=sorted(MAC_OPERATORS),
                profiler_flops_by_operator=dict(counted),
                profiler_non_mac_flops_by_operator=dict(other),
                profiler_ops_without_flop_estimate=dict(omitted))


def load_plan():
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, found {len(test)}')
    names = {str(row[0]) for row in test}
    warm = [(i, row) for i, row in enumerate(train) if str(row[0]) not in names][:WARMUPS]
    for _, row in warm + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty FLIR expression')
    return train_path, test_path, warm, list(enumerate(test))


class Runtime:
    def __init__(self, device):
        cfg = Config.fromfile(str(CONFIG))
        cfg.model.language_model.name = str(LANGUAGE)
        cfg.model.backbone.init_cfg = None
        self.model = init_detector(cfg, str(CHECKPOINT), device=device)
        self.model.eval()
        self.pipeline = Compose([x for x in get_test_pipeline_cfg(cfg)
                                 if x.get('type') != 'LoadAnnotations'])
        self.device = device
        self.request_count = 0

    @torch.inference_mode()
    def request(self, record, index, timed=False, profile=False):
        filename, _, _, phrase = record[:4]
        path = image_path(filename)
        with Image.open(path) as source:
            width, height = source.size
        data = self.pipeline({'img_path': str(path), 'img_id': 0, 'text': str(phrase).replace('\n', ' ').strip(),
                              'custom_entities': False, 'tokens_positive': -1})
        data['inputs'] = [data['inputs']]
        data['data_samples'] = [data['data_samples']]
        started = time.perf_counter_ns() if timed else None
        def infer():
            result = self.model.test_step(data)[0]
            instances = result.pred_instances
            if len(instances) == 0:
                return None, None
            top = int(instances.scores.argmax().item())
            raw = instances.bboxes[top].detach().float().cpu().tolist()
            score = float(instances.scores[top].detach().float().cpu().item())
            return clip_box(raw, width, height), score
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA],
                                        with_flops=True, record_shapes=False, profile_memory=False) as trace:
                pred, score = infer(); torch.cuda.synchronize(self.device)
            computed = profile_ops(trace)
        else:
            pred, score = infer(); torch.cuda.synchronize(self.device); computed = {}
        elapsed = (time.perf_counter_ns() - started) / 1e9 if timed else None
        gt = gt_box(record); iou = float(box_iou_float32(pred, gt)) if pred is not None else 0.0
        self.request_count += 1
        row = dict(index=index, split='test', filename=str(filename), caption=str(phrase), width=width,
                   height=height, gt_xyxy=gt, pred_xyxy=pred, score=score, iou=iou,
                   pipeline='official MMDetection test pipeline', selection='highest-score box', **computed)
        if timed:
            row['request_seconds'] = elapsed
        return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    train_path, test_path, warm, test = load_plan()
    digest = sha256(CHECKPOINT)
    if not digest.startswith('34dcdc53'):
        raise ValueError(f'Swin-L checkpoint hash mismatch: {digest}')
    print(f'Preflight: MM-GroundingDINO Swin-L RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; '
          'batch=1; official short-edge800/long-edge1333 FP32; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    out = args.output.resolve(); allowed = (ROOT / 'runs/efficiency_rgb/mmgdino_swin_l').resolve()
    if out == allowed or not out.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh child under {allowed}')
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'protocol.json', dict(method='MM-GroundingDINO Swin-L official RGB REC efficiency', model='OpenMMLab MM-Grounding-DINO Swin-L',
        config=str(CONFIG), checkpoint=str(CHECKPOINT), checkpoint_sha256=digest, language_encoder=str(LANGUAGE),
        task=TASK, preprocessing='official MMDetection resize short edge 800, long edge <=1333, keep ratio',
        selection='single highest-score box; no GT selection or filtering', precision='official FP32 MMDetection config',
        execution='one native model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timed; same instance index0 GMAC profile',
        warmup_count=WARMUPS, test_count=REQUESTS, gmac_policy='fixed test index0; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={'train': sha256(train_path), 'test': sha256(test_path)},
        environment={n: importlib.metadata.version(n) for n in ('torch', 'mmcv', 'mmengine', 'mmdet')}))
    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler(); runtime = None; closed = False
    try:
        sampler.start(); runtime = Runtime('cuda:0')
        params = sum(p.numel() for p in runtime.model.parameters())
        info = dict(model_load_count=1, model_request_count=0, parameter_count=params,
                    parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid)
        atomic_json(out / 'runtime.json', info)
        sampler.set_phase('warmup')
        with (out / 'warmup.jsonl').open('x') as stream:
            for index, record in warm:
                runtime.request(record, index)
                stream.write(json.dumps({'index': index, 'filename': str(record[0]), 'phase': 'warmup'}) + '\n')
        sampler.set_phase('measure'); measured = []; started = time.perf_counter()
        with (out / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True); measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                if done % 20 == 0 or done == len(selected):
                    print(f'FLIR/test {done}/{len(selected)} Acc50={100*sum(x["iou"]>=.5 for x in measured)/done:.2f} '
                          f'Acc70={100*sum(x["iou"]>=.7 for x in measured)/done:.2f} invalid={sum(x["pred_xyxy"] is None for x in measured)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop(); nv = sampler.summary(); sampler.close(); closed = True
        info['model_request_count'] = runtime.request_count
        summary = timing_summary(measured); summary.update(info, complete_formal_result=(not args.smoke_only and len(measured) == REQUESTS),
            pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0), 'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nv)
        atomic_json(out / 'measure_summary.json', summary)
        sampler = NvmlSampler(); sampler.start(); sampler.set_phase('profile')
        validate_profile_sample(dict(index=0, split='test', filename=str(test[0][1][0]), caption=str(test[0][1][3])))
        profile = runtime.request(test[0][1], 0, profile=True)
        sampler.stop(); pnv = sampler.summary(); sampler.close(); closed = True
        profile.update(info, model_reused=True, model_reloaded=False, extra_warmup=False,
                       fixed_sample=PROFILE_SAMPLE, nvml=pnv,
                       prediction_equal={k: profile.get(k) == measured[0].get(k) for k in ('pred_xyxy', 'score')})
        prof_summary = single_sample_summary([profile]); prof_summary.update(profile)
        atomic_json(out / 'profile_summary.json', prof_summary)
        if args.smoke_only:
            if not all(profile['prediction_equal'].values()) or not prof_summary['successfully_traced']:
                raise RuntimeError('MM-GroundingDINO smoke mismatch or profile failure')
            atomic_json(out / 'smoke_summary.json', dict(passed=True, diagnostic_only=True,
                timed_requests=len(measured), warmup_requests=len(warm), model_load_count=1,
                same_model_instance=True, gmacs=profile.get('gmacs')))
            print('MM-GroundingDINO Swin-L GPU smoke passed: official pipeline and fixed-sample profile verified', flush=True)
    finally:
        if not closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__':
    main()
