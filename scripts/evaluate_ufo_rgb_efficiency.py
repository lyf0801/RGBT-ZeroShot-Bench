#!/usr/bin/env python3
"""Measure official UFO-InternVL2.5-8B-REC RGB efficiency on FLIR/test."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / '.venvs/ufo_zenith/runtime'), str(ROOT / 'vendor/UFO_zenith')]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from ufo_integrity_zenith import verify
from ufo_runtime_zenith import Runtime
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
CHECKPOINT = ROOT / 'checkpoints/ufo-internvl25-rec'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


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


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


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
                gmacs=macs / 1e9 if macs else None,
                gflops=2 * macs / 1e9 if macs else None,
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
    test_names = {str(row[0]) for row in test}
    warm = [(i, row) for i, row in enumerate(train) if str(row[0]) not in test_names][:WARMUPS]
    for _, row in warm + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty FLIR expression')
    return train_path, test_path, warm, list(enumerate(test))


def run_request(runtime, record, index, timed=False, profile=False):
    path = image_path(record[0])
    started = time.perf_counter_ns() if timed else None
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(path, str(record[3]))
            torch.cuda.synchronize()
        result.update(profile_ops(trace))
    else:
        result = runtime(path, str(record[3]))
        torch.cuda.synchronize()
    gt = gt_box(record)
    pred = result.get('pred_xyxy')
    row = dict(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
               gt_xyxy=gt, iou=float(box_iou_float32(pred, gt)) if pred else 0.0, **result)
    if timed:
        row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    train_path, test_path, warm, test = load_plan()
    integrity = verify(CHECKPOINT, ROOT)
    print(f'Preflight: UFO-InternVL2.5-8B-REC RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUPS}; official MMDetection pipeline/greedy; '
          f'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/ufo').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh child under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    runtime_source = ROOT / 'scripts/ufo_runtime_zenith.py'
    protocol = dict(method='UFO-InternVL2.5-8B-REC official RGB efficiency', modality='RGB',
                    author_inference_source='vendor/UFO_zenith/mmdet/models/detectors/ufo_internvl.py',
                    prompt='official UFOInternVLGroundHead template: Where can we locate {class_name} in the image?',
                    preprocessing='official UFO REC-ft MMDetection test pipeline; native 896/448 tiles and ImageNet normalization',
                    decoding='official native single REC box; FP32 head with author BF16 autocast where supported; greedy max_new_tokens=30',
                    execution='one native UFO model load; 20 disjoint FLIR/train warmups; full FLIR/test timed; same instance fixed test index0 GMAC profile',
                    warmup_count=WARMUPS, test_count=REQUESTS,
                    gmac_policy='fixed test index0; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
                    annotations={'train': sha256(train_path), 'test': sha256(test_path)},
                    checkpoint_integrity=integrity,
                    runtime_sha256=sha256(runtime_source),
                    environment={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'Pillow')})
    atomic_json(output / 'protocol.json', protocol)
    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler(); runtime = None; closed = False
    try:
        sampler.start()
        runtime = Runtime(CHECKPOINT, 'cuda:0', ROOT, output)
        params = sum(p.numel() for p in runtime.model.parameters())
        info = dict(model_load_count=1, model_request_count=0, parameter_count=params,
                    parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0),
                    gpu_uuid=sampler.uuid, loading=runtime.loading)
        atomic_json(output / 'runtime.json', info)
        sampler.set_phase('warmup')
        with (output / 'warmup.jsonl').open('x') as stream:
            for index, record in warm:
                run_request(runtime, record, index)
                stream.write(json.dumps({'index': index, 'filename': str(record[0]), 'phase': 'warmup'}) + '\n')
        sampler.set_phase('measure'); measured = []; started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = run_request(runtime, record, index, timed=True)
                measured.append(row); stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                if done % 20 == 0 or done == len(selected):
                    print(f'FLIR/test {done}/{len(selected)} Acc50={100*sum(x["iou"] >= .5 for x in measured)/done:.2f} '
                          f'Acc70={100*sum(x["iou"] >= .7 for x in measured)/done:.2f} '
                          f'invalid={sum(x.get("pred_xyxy") is None for x in measured)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop(); nvml = sampler.summary(); sampler.close(); closed = True
        info['model_request_count'] = len(warm) + len(measured)
        summary = timing_summary(measured)
        summary.update(info, complete_formal_result=(not args.smoke_only and len(measured) == REQUESTS),
                       pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0),
                                            'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)
        sampler = NvmlSampler(); sampler.start(); sampler.set_phase('profile')
        validate_profile_sample({'index': 0, 'split': 'test', 'filename': str(test[0][1][0]), 'caption': str(test[0][1][3])})
        profile = run_request(runtime, test[0][1], 0, profile=True)
        sampler.stop(); profile_nvml = sampler.summary(); sampler.close(); closed = True
        profile.update(info, model_reused=True, model_reloaded=False, extra_warmup=False,
                       fixed_sample=PROFILE_SAMPLE, nvml=profile_nvml,
                       prediction_equal={k: profile.get(k) == measured[0].get(k)
                                          for k in ('raw_response', 'pred_xyxy')})
        ps = single_sample_summary([profile]); ps.update(profile)
        atomic_json(output / 'profile_summary.json', ps)
        if args.smoke_only:
            if not all(profile['prediction_equal'].values()) or not ps['successfully_traced']:
                raise RuntimeError('UFO smoke mismatch or profile failure')
            atomic_json(output / 'smoke_summary.json', dict(passed=True, diagnostic_only=True,
                        timed_requests=len(measured), warmup_requests=len(warm), model_load_count=1,
                        same_model_instance=True, gmacs=profile.get('gmacs')))
            print('UFO GPU smoke passed: official RGB pipeline and fixed-sample profile verified', flush=True)
    finally:
        if not closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__':
    main()
