#!/usr/bin/env python3
"""Measure the accepted ASMv2 RGB inference path with one loaded model."""

import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from PIL import Image

import evaluate_asmv2 as baseline
from rexseek_resume import append_row, read_rows
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary


ROOT = baseline.ROOT
MOUNT_HOME = ROOT.parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/asmv2-13b'
SAVED_RGB = ROOT / 'runs/custom_official_rgb/asmv2/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
PACKAGES = ('torch', 'torchvision', 'transformers', 'accelerate',
            'tokenizers', 'sentencepiece', 'numpy')


def package_versions():
    model = json.loads((ROOT / 'configs/environments/models/asmv2.json').read_text())
    lock_path = ROOT / model['requirements']
    pinned = dict(line.split('==', 1) for line in lock_path.read_text().splitlines()
                  if '==' in line)
    actual = {name: importlib.metadata.version(name) for name in PACKAGES}
    mismatches = {name: (pinned[name], value) for name, value in actual.items()
                  if value != pinned[name]}
    if mismatches:
        raise RuntimeError(f'ASMv2 RGB dependency versions differ (pinned, loaded): {mismatches}')
    return actual


def plan(allow_relocation):
    protocol_file = SAVED_RGB / 'protocol.json'
    protocol = json.loads(protocol_file.read_text())
    commit = subprocess.check_output(
        ['git', '-C', str(ROOT / 'vendor/AllSeeing'), 'rev-parse', 'HEAD'], text=True).strip()
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text())
    if (commit != baseline.COMMIT or commit != protocol['source_commit']
            or integrity['revision'] != baseline.REVISION or integrity != protocol['weight_integrity']
            or protocol['input_modality'] != 'RGB' or protocol['limit'] is not None):
        raise ValueError('ASMv2 source or checkpoint differs from the accepted full RGB run')
    clip = ROOT / 'checkpoints/clip-vit-large-patch14-336'
    required = [MODEL / name for name in integrity['sha256']]
    required += [MODEL / 'config.json', clip / 'config.json', clip / 'preprocessor_config.json',
                 clip / 'pytorch_model.bin']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    image_root = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
    records = {}
    for split in ('train', 'test'):
        annotation = baseline.split_path(DATA / 'ref_data_shuffled', DATASET, split)
        if baseline.sha256(annotation) != protocol['annotations'][f'{DATASET}/{split}']:
            raise ValueError(f'Annotation differs from the full ASMv2 RGB run: {annotation}')
        records[split] = torch.load(annotation, map_location='cpu', weights_only=False)
    test = records['test']
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test requests, found {len(test)}')
    test_filenames = {row[0] for row in test}
    warmup = [(i, row) for i, row in enumerate(records['train']) if row[0] not in test_filenames][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError(f'Expected {WARMUP} FLIR/train warmup requests disjoint from test images')

    def prepare(split, indexed):
        items = []
        for index, row in indexed:
            image_path = image_root / row[0]
            if allow_relocation and not image_path.is_file():
                destination = image_path.resolve()
                old_home = Path('../..')
                if image_path.is_symlink() and destination.is_relative_to(old_home):
                    image_path = MOUNT_HOME / destination.relative_to(old_home)
            if not image_path.is_file() or not str(row[3]).strip():
                raise ValueError(f'Missing RGB image or expression at {split}:{index}: {image_path}')
            identity = dict(index=index, split=split, filename=row[0], caption=str(row[3]),
                            gt_xyxy=baseline.ground_truth(row))
            items.append((identity, image_path))
        return items

    warmup = prepare('train', warmup)
    test = prepare('test', enumerate(test))
    historic = read_rows(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(historic) != len(test):
        raise ValueError('Incomplete historical ASMv2 FLIR/test predictions')
    for (identity, _), previous in zip(test, historic):
        if any(identity[key] != previous.get(key) for key in ('index', 'filename', 'caption', 'gt_xyxy')):
            raise ValueError(f'Historical ASMv2 FLIR/test identity mismatch at {identity["index"]}')
    return protocol_file, protocol, warmup, test, historic


def infer(runtime, identity, image):
    answer, prompt = runtime(image, identity['caption'], identity['index'])
    width, height = image.size
    prediction = baseline.parse_box(answer, width, height)
    return dict(width=width, height=height, response=answer, prompt=prompt, pred_xyxy=prediction)


def read_image(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def parameters(model):
    counted = {id(parameter): parameter.numel()
               for module in (model, model.get_vision_tower())
               for parameter in module.parameters()}
    total = sum(counted.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                scope='ASMv2 language, vision and projector; identical Parameter objects counted once')


def profile(runtime, identity, image):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, with_flops=True) as trace:
        prediction = infer(runtime, identity, image)
        torch.cuda.synchronize()
    flops = Counter()
    for event in trace.key_averages():
        if event.flops and event.key in MAC_OPERATORS:
            flops[event.key] += event.flops
    if not flops:
        raise RuntimeError('PyTorch profiler reported no supported multiply-accumulate operations')
    total = sum(flops.values())
    return dict(prediction, profiler_flops_by_operator=dict(flops),
                gmacs=total / 2e9, gflops=total / 1e9)


def show_progress(stage, done, planned, started):
    if done % 20 == 0 or done == planned:
        print(f'{stage}: {done}/{planned} elapsed={time.perf_counter()-started:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan-only', action='store_true')
    modes.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    packages = package_versions()
    protocol_file, accepted, warmup, test, historic = plan(allow_relocation=diagnostic)
    print(f'Preflight: ASMv2 RGB FLIR/test={len(test)}, train warmup={len(warmup)}, batch=1; '
          f'python={sys.executable}; packages={packages}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for efficiency timing')
    path_group = 'efficiency_diagnostics' if diagnostic else 'efficiency_rgb'
    output_root = (ROOT / 'runs' / path_group / 'asmv2').resolve()
    output = args.output.resolve()
    if output == output_root or not output.is_relative_to(output_root):
        raise ValueError(f'Choose a fresh output directory below {output_root}')
    output.mkdir(parents=True, exist_ok=False)
    count = args.diagnostic_limit or len(test)
    sources = [Path(__file__), Path(baseline.__file__), ROOT / 'scripts/asmv2_runtime.py',
               ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py',
               ROOT / 'scripts/custom_tasks/asmv2_rgb_efficiency.sh']
    fields = ('model', 'source_commit', 'weight_revision', 'weight_integrity',
              'input_modality', 'input_size', 'precision', 'preprocessing', 'prompt',
              'conversation', 'generation', 'seed_policy', 'box_policy', 'invalid_policy', 'iou')
    atomic_json(output / 'protocol.json', dict(
        **{key: accepted[key] for key in fields},
        accepted_rgb_protocol_sha256=baseline.sha256(protocol_file),
        source_sha256={str(path.relative_to(ROOT)): baseline.sha256(path) for path in sources},
        annotations={key: accepted['annotations'][key] for key in (f'{DATASET}/train', f'{DATASET}/test')},
        diagnostic_only=diagnostic, batch_size=1, warmup_requests=WARMUP,
        requested_test_size=count, formal_test_size=REQUESTS, repetitions=1,
        warmup_policy='first 20 FLIR/train requests with image filenames absent from FLIR/test',
        execution='load once, warm up once, save timing, profile fixed FLIR/test index0 with same model',
        timing='decoded RGB PIL and caption to decoded answer and parsed box, CUDA synchronized',
        nvml_target_interval_ms=10, gmac_workload=PROFILE_POLICY, gmac_policy='PyTorch profiler supported matrix/convolution ops; 1 MAC = 2 FLOPs'))

    sampler = NvmlSampler()
    measured = []
    try:
        sampler.start()
        started = time.perf_counter()
        runtime = baseline.ASMv2Runtime(MODEL, 'cuda:0')
        torch.cuda.synchronize()
        startup_seconds = time.perf_counter() - started
        execution = dict(pid=os.getpid(), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, packages=packages, executable=sys.executable, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
            torch_threads=torch.get_num_threads(), startup_seconds=startup_seconds,
            parameters=parameters(runtime.model)))

        sampler.set_phase('warmup')
        started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (identity, path) in enumerate(warmup, 1):
                prediction = infer(runtime, identity, read_image(path))
                torch.cuda.synchronize()
                append_row(stream, dict(identity, **prediction))
                show_progress('warmup', done, WARMUP, started)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler.set_phase('measured')
        started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (identity, path) in enumerate(test[:count], 1):
                image = read_image(path)
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                prediction = infer(runtime, identity, image)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - begin) / 1e9
                box = prediction['pred_xyxy']
                iou = baseline.box_iou_float32(box, identity['gt_xyxy']) if box is not None else 0.0
                row = dict(identity, **prediction, request_seconds=elapsed, iou=iou)
                append_row(stream, row)
                measured.append(row)
                show_progress('measure', done, count, started)
        sampler.set_phase('measure_finished')
        sampler.stop()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                     reserved_bytes=torch.cuda.max_memory_reserved())
        memory = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(row) + '\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        timing = timing_summary(measured)
        timing.update(**execution, complete_formal_result=not diagnostic and not memory['sampling_errors'],
                      pytorch_peak_memory=peaks, nvml=memory,
                      historical_rgb_differences={
                          key: [i for i, (row, previous) in enumerate(zip(measured, historic))
                                if row[key] != previous.get(key)]
                          for key in ('prompt', 'response', 'pred_xyxy')})
        atomic_json(output / 'measure_summary.json', timing)
        print(f'Saved timing and memory: {output / "measure_summary.json"}', flush=True)
    finally:
        # No monitor thread remains active when the profiler begins.
        sampler.stop_event.set()
        if sampler.thread is not None:
            sampler.thread.join()
        sampler.close()

    traced = 0
    operator_totals = Counter()
    prediction_differences = []
    started = time.perf_counter()
    with (output / 'profile_requests.jsonl').open('x', encoding='utf-8') as stream:
        for done, (identity, path) in enumerate(test[:PROFILE_REQUESTS], 1):
            validate_profile_sample(identity)
            result = profile(runtime, identity, read_image(path))
            traced += 1
            operator_totals.update(result['profiler_flops_by_operator'])
            if any(result[key] != measured[done-1][key] for key in ('response', 'pred_xyxy')):
                prediction_differences.append(identity['index'])
            profile_row = dict(identity, **result)
            append_row(stream, profile_row)
            show_progress('profile', done, PROFILE_REQUESTS, started)
    total_flops = sum(operator_totals.values())
    atomic_json(output / 'profile_summary.json', dict(
        **execution, **single_sample_summary([profile_row]),
        complete_formal_result=not diagnostic and traced == PROFILE_REQUESTS,
        profiler_flops_by_operator=dict(operator_totals),
        prediction_differences_from_measure=prediction_differences))
    print(f'Saved partial-coverage GMACs: {output / "profile_summary.json"}', flush=True)


if __name__ == '__main__':
    main()
