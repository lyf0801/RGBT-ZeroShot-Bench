#!/usr/bin/env python3
"""Measure the accepted VisionReasoner-7B RGB REC path on FLIR/test."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"),
                str(ROOT / "vendor/VisionReasoner_zenith"),
                str(ROOT / ".venvs/visionreasoner_zenith/runtime"),
                str(ROOT / ".venvs/egm/lib/python3.12/site-packages")]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/visionreasoner-7b'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(jsonable(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, 'item'):
        try:
            return value.item()
        except Exception:
            pass
    return value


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
    return dict(
        status='partial' if macs else 'no_supported_mac_estimate',
        gmacs=macs / 1e9 if macs else None,
        gflops=2 * macs / 1e9 if macs else None,
        counted_mac_operators=sorted(MAC_OPERATORS),
        profiler_flops_by_operator=dict(counted),
        profiler_non_mac_flops_by_operator=dict(other),
        profiler_ops_without_flop_estimate=dict(omitted),
    )


def load_plan():
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, found {len(test)}')
    test_images = {str(row[0]) for row in test}
    warmup = [(i, row) for i, row in enumerate(train)
              if str(row[0]) not in test_images][:WARMUPS]
    if len(warmup) != WARMUPS:
        raise ValueError(f'Could not select {WARMUPS} image-disjoint warmups')
    for _, row in warmup + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty referring expression')
    return train_path, test_path, warmup, list(enumerate(test))


class Runtime:
    def __init__(self, device):
        from visionreasoner_runtime_zenith import Runtime as AcceptedRuntime
        self.accepted = AcceptedRuntime(MODEL, device, ROOT)
        self.model = self.accepted.core.reasoning_model
        self.loading = self.accepted.loading
        self.device = self.accepted.device
        self.count = 0

    def request(self, record, index, timed=False, profile=False):
        path = image_path(record[0])
        with Image.open(path) as image:
            width, height = image.size
        started = time.perf_counter_ns() if timed else None

        def infer():
            result = self.accepted(path, str(record[3]))
            return result

        if profile:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    with_flops=True, record_shapes=False,
                    profile_memory=False) as trace:
                result = infer()
                torch.cuda.synchronize(self.device)
            result.update(profile_ops(trace))
        else:
            result = infer()
            torch.cuda.synchronize(self.device)
        self.count += 1
        gt = gt_box(record)
        pred = result.get('pred_xyxy')
        row = dict(index=index, split='test', filename=str(record[0]),
                   caption=str(record[3]), input_phrase=str(record[3]),
                   width=width, height=height, gt_xyxy=gt,
                   iou=box_iou_float32(pred, gt) if pred is not None else 0.0)
        row.update(result)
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
    print(f'Preflight: VisionReasoner-7B RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUPS}; official resize840/BF16/FA2/greedy2048; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/visionreasoner').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh child under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'protocol.json', dict(
        method='VisionReasoner-7B official RGB efficiency', modality='RGB',
        preprocessing='accepted VisionReasoner official resize 840x840 bilinear; use_fast=False',
        prompt='official DETECTION_TEMPLATE; expression lower().strip(\'."?!\')',
        generation={'dtype': 'bfloat16', 'attention': 'flash_attention_2',
                    'do_sample': False, 'max_new_tokens': 2048},
        parsing='official extract_bbox_points_think; first emitted native bbox only',
        execution='one native model; 20 disjoint train warmups; full FLIR/test; fixed test index0 GMAC',
        warmup_count=WARMUPS, test_count=REQUESTS,
        gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={'train': sha(train_path), 'test': sha(test_path)},
        checkpoint_sha256=sha(MODEL / 'integrity_verified.json')))
    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler()
    closed = False
    try:
        sampler.start()
        runtime = Runtime('cuda:0')
        params = sum(p.numel() for p in runtime.model.parameters())
        atomic_json(output / 'runtime.json', jsonable(dict(
            model_load_count=1, model_request_count=0, parameter_count=params,
            parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0),
            gpu_uuid=sampler.uuid, loading=runtime.loading)))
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
                       complete_formal_result=(not args.smoke_only and len(rows) == REQUESTS),
                       parameter_count=params, parameter_count_b=params / 1e9,
                       pytorch_peak_memory={
                           'allocated_bytes': torch.cuda.max_memory_allocated(0),
                           'reserved_bytes': torch.cuda.max_memory_reserved(0)},
                       nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)

        sampler = NvmlSampler()
        sampler.start()
        sampler.set_phase('profile')
        validate_profile_sample({'index': 0, 'split': 'test',
                                 'filename': str(test[0][1][0]),
                                 'caption': str(test[0][1][3])})
        profile_row = runtime.request(test[0][1], 0, profile=True)
        sampler.stop()
        profile_row['nvml'] = sampler.summary()
        sampler.close()
        closed = True
        profile_row['model_reused'] = True
        profile_row['model_reloaded'] = False
        profile_row['extra_warmup'] = False
        profile_row['fixed_sample'] = PROFILE_SAMPLE
        profile_summary = single_sample_summary([profile_row])
        profile_summary.update(profile_row)
        atomic_json(output / 'profile_summary.json', jsonable(profile_summary))
        if args.smoke_only:
            if not profile_summary['successfully_traced']:
                raise RuntimeError('VisionReasoner smoke profile failed')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, timed_requests=len(rows),
                warmup_requests=len(warmup), model_load_count=1,
                same_model_instance=True, gmacs=profile_row.get('gmacs')))
            print('VisionReasoner GPU smoke passed', flush=True)
    finally:
        if not closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
