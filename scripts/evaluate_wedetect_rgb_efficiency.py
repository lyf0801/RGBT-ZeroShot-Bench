#!/usr/bin/env python3
"""Measure the accepted WeDetect-Base-Uni + WeDetect-Ref-4B RGB path."""
import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/WeDetect')]
import numpy as np
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32
from wedetect_protocol import validate_selection

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/wedetect-ref-4b'
PROPOSER = ROOT / 'checkpoints/wedetect-base-uni/wedetect_base_uni.pth'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
REVISION = '990e6a9320e0a04f08c6c1e9760c3f0e8f6ba9ef'
PROPOSER_SHA256 = 'e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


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


def image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            relocated = ROOT.parents[1] / target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


def load_plan():
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, found {len(test)}')
    test_images = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train)
              if str(row[0]) not in test_images][:WARMUPS]
    if len(warmup) != WARMUPS:
        raise ValueError(f'Could not select {WARMUPS} image-disjoint train warmups')
    for _, row in warmup + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty referring expression')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                  caption=str(test[0][3])))
    return train_path, test_path, warmup, list(enumerate(test))


class Runtime:
    def __init__(self, output):
        from wedetect_runtime import WeDetectRuntime
        self.native = WeDetectRuntime(MODEL, output, 'cuda:0')
        self.model = self.native.model
        self.detector = self.native.detector
        self.count = 0

    def request(self, record, index, timed=False, profile=False):
        path = image_path(record[0])
        started = time.perf_counter_ns() if timed else None
        with Image.open(path) as source:
            image = source.convert('RGB')

        def infer():
            result = self.native(image, str(record[0]), str(record[3]), path)
            parsed = validate_selection(result)
            return result, parsed

        if profile:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    with_flops=True, record_shapes=False, profile_memory=False) as trace:
                result, parsed = infer()
                torch.cuda.synchronize()
            compute = profile_ops(trace)
        else:
            result, parsed = infer()
            torch.cuda.synchronize()
            compute = {}
        self.count += 1
        gt = gt_box(record)
        row = dict(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
                   input_phrase=str(record[3]), width=image.width, height=image.height, gt_xyxy=gt,
                   iou=box_iou_float32(parsed['pred_xyxy'], gt)
                       if parsed['pred_xyxy'] is not None else 0.0)
        row.update(result)
        row.update(parsed)
        row.update(compute)
        if timed:
            row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
        return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    train_path, test_path, warmup, test = load_plan()
    print(f'Preflight: WeDetect-Ref-4B + Base-Uni RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUPS}; native BF16/FA2/single-forward top1; '
          'per-RGB-image proposal cache; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/wedetect').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh child under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    accepted_path = ROOT / 'configs/efficiency/wedetect.json'
    accepted = json.loads(accepted_path.read_text())
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text())
    if (accepted.get('checkpoint_integrity') != integrity or integrity.get('revision') != REVISION
            or accepted.get('proposer_sha256') != PROPOSER_SHA256
            or sha(PROPOSER) != PROPOSER_SHA256):
        raise ValueError('WeDetect checkpoints differ from the accepted RGB protocol')
    atomic_json(output / 'protocol.json', dict(
        method='WeDetect-Ref-4B + WeDetect-Base-Uni accepted RGB efficiency',
        modality='RGB', accepted_rgb_protocol_sha256=sha(accepted_path),
        revision=REVISION, checkpoint_integrity=integrity,
        proposer_sha256=PROPOSER_SHA256,
        source_sha256=accepted['source_sha256'], prompt=accepted['prompt'],
        preprocessing=accepted['preprocessing'], proposals=accepted['proposals'],
        precision=accepted['precision'], inference=accepted['inference'],
        execution='one loaded Ref+Base-Uni pair; fresh per-image cache; 20 disjoint train warmups; full FLIR/test; same-instance fixed test index0 GMAC',
        warmup_count=WARMUPS, test_count=REQUESTS,
        gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={'train': sha(train_path), 'test': sha(test_path)}))
    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler()
    closed = False
    try:
        random.seed(20)
        np.random.seed(20)
        torch.manual_seed(20)
        torch.cuda.manual_seed_all(20)
        sampler.start()
        runtime = Runtime(output)
        ref_params = sum(parameter.numel() for parameter in runtime.model.parameters())
        proposer_params = sum(parameter.numel() for parameter in runtime.detector.parameters())
        params = ref_params + proposer_params
        atomic_json(output / 'runtime.json', dict(
            model_load_count=1, model_request_count=0,
            parameter_count=params, parameter_count_b=params / 1e9,
            ref_parameter_count=ref_params, proposer_parameter_count=proposer_params,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        sampler.set_phase('warmup')
        with (output / 'warmup.jsonl').open('x') as stream:
            for index, record in warmup:
                runtime.request(record, index)
                stream.write(json.dumps({'index': index, 'filename': str(record[0]),
                                         'phase': 'warmup'}) + '\n')
        sampler.set_phase('measured')
        rows = []
        started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == len(selected):
                    print(f'FLIR/test {done}/{len(selected)} '
                          f'Acc50={100*sum(r["iou"]>=.5 for r in rows)/done:.2f} '
                          f'Acc70={100*sum(r["iou"]>=.7 for r in rows)/done:.2f} '
                          f'invalid={sum(r["pred_xyxy"] is None for r in rows)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop()
        nvml = sampler.summary()
        sampler.close()
        closed = True
        summary = timing_summary(rows)
        summary.update(model_load_count=1, model_request_count=runtime.count,
                       timed_request_count=len(rows), warmup_request_count=len(warmup),
                       parameter_count=params, parameter_count_b=params / 1e9,
                       ref_parameter_count=ref_params, proposer_parameter_count=proposer_params,
                       complete_formal_result=(not args.smoke_only and len(rows) == REQUESTS),
                       pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0),
                                            'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)

        # Force one cache miss for the fixed profile sample so GMACs covers the
        # full proposal+Ref request, while keeping the same resident models.
        first_name = str(test[0][1][0])
        cache_key = hashlib.sha256(first_name.encode()).hexdigest()
        cache_path = output / 'proposal_cache' / f'{cache_key}.json'
        if cache_path.exists():
            cache_path.unlink()
        sampler = NvmlSampler()
        sampler.start()
        sampler.set_phase('profile')
        profile_row = runtime.request(test[0][1], 0, profile=True)
        sampler.stop()
        profile_row['nvml'] = sampler.summary()
        sampler.close()
        closed = True
        profile_row.update(model_reused=True, model_reloaded=False, extra_warmup=False,
                           fixed_sample=PROFILE_SAMPLE,
                           proposal_cache_bypassed_for_profile=True)
        profile_summary = single_sample_summary([profile_row])
        profile_summary.update(profile_row)
        atomic_json(output / 'profile_summary.json', profile_summary)
        atomic_json(output / 'runtime.json', dict(
            model_load_count=1, model_request_count=runtime.count,
            parameter_count=params, parameter_count_b=params / 1e9,
            ref_parameter_count=ref_params, proposer_parameter_count=proposer_params,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        if args.smoke_only:
            matches = all(profile_row.get(key) == rows[0].get(key)
                          for key in ('response', 'pred_xyxy', 'candidate_boxes', 'prompt'))
            if not profile_summary['successfully_traced'] or not matches:
                raise RuntimeError('WeDetect smoke profile/output check failed')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, timed_requests=len(rows),
                warmup_requests=len(warmup), model_load_count=1,
                same_model_instance=True, profile_matches_timed_sample=matches,
                gmacs=profile_row.get('gmacs')))
            print('WeDetect GPU smoke passed', flush=True)
    finally:
        if not closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
