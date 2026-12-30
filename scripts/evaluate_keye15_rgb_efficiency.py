#!/usr/bin/env python3
"""One-process Keye-VL-1.5 RGB efficiency measurement."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import torch
from PIL import Image

from datasets.rgbt_grounding import split_path
from keye15_runtime import KeyeRuntime
from rec_evaluation import seed_for, source_files
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_compat import verify_evaluator
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATA_ROOT = DATA / 'image_data'
CHECKPOINT = ROOT / 'checkpoints/keye-vl-1_5-8b'
ACCEPTED = ROOT / 'configs/efficiency/keye15.json'
HISTORY = ROOT / 'runs/custom_official_rgb/keye15/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(json_safe(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def gt_box(record):
    x, y, width, height = map(float, record[2])
    return [x, y, x + width, y + height]


def resolve_rgb(filename):
    path = DATA_ROOT / 'rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1]))) / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete prediction file: {path}')
    return [json.loads(line) for line in raw.splitlines()]


def load_plan():
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    marker = CHECKPOINT / 'integrity_verified.json'
    if sha256(marker) != accepted['checkpoint_manifest_sha256']:
        raise RuntimeError('Keye checkpoint manifest differs from accepted RGB protocol')
    verify_evaluator('keye15', accepted['source_sha256'], source_files('keye15'), prefix='scripts')
    expected_versions = accepted['versions']
    actual_versions = {name: importlib.metadata.version(name) for name in expected_versions}
    if actual_versions != expected_versions:
        raise RuntimeError(f'Keye accepted versions differ: expected {expected_versions}, got {actual_versions}')

    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    annotation_hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    if annotation_hashes['train'] != accepted['annotations_sha256'][f'{DATASET}/train']:
        raise RuntimeError('FLIR/train annotation differs from accepted Keye RGB protocol')
    if annotation_hashes['test'] != accepted['annotations_sha256'][f'{DATASET}/test']:
        raise RuntimeError('FLIR/test annotation differs from accepted Keye RGB protocol')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise RuntimeError(f'Expected {REQUESTS} FLIR/test records, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise RuntimeError('Could not select 20 image-disjoint FLIR/train warmup records')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty expression at record {index}')
        resolve_rgb(record[0])

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise RuntimeError(f'Accepted Keye RGB history is incomplete: {len(history)}')
    for index, (record, row) in enumerate(zip(test, history)):
        if (row.get('index') != index or row.get('filename') != str(record[0])
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt_box(record)
                or row.get('modality') != 'RGB'):
            raise RuntimeError(f'Accepted Keye RGB identity mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]), caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), annotation_hashes


def request(runtime, index, record, split='test', timed=False, profile=False):
    image_path = resolve_rgb(record[0])
    started = time.perf_counter_ns() if timed else None
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(image_path, str(record[3]), seed_for('keye15', DATASET, split, index, str(record[3])))
            torch.cuda.synchronize()
    else:
        result = runtime(image_path, str(record[3]), seed_for('keye15', DATASET, split, index, str(record[3])))
        torch.cuda.synchronize()
    gt = gt_box(record)
    pred = result.get('pred_xyxy')
    row = dict(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
               modality='RGB', gt_xyxy=gt, iou=float(box_iou_float32(pred, gt)) if pred is not None else 0.0,
               **result)
    if timed:
        row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    if profile:
        counted, other, omitted = {}, {}, {}
        for event in trace.key_averages():
            flops = int(event.flops or 0)
            if flops and event.key in MAC_OPERATORS:
                counted[event.key] = counted.get(event.key, 0) + flops
            elif flops:
                other[event.key] = other.get(event.key, 0) + flops
            else:
                omitted[event.key] = omitted.get(event.key, 0) + int(event.count)
        macs = sum(counted.values()) / 2
        row.update(status='partial' if macs else 'no_supported_mac_estimate',
                   gmacs=macs / 1e9 if macs else None,
                   gflops=2 * macs / 1e9 if macs else None,
                   counted_mac_operators=sorted(MAC_OPERATORS),
                   profiler_flops_by_operator=counted,
                   profiler_non_mac_flops_by_operator=other,
                   profiler_ops_without_flop_estimate=omitted)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    accepted, train_path, test_path, warmup, test, annotation_hashes = load_plan()
    print(f'Preflight: Keye-VL-1.5-8B RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUP}; batch=1; native REC/FP32?={accepted["versions"]}', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/keye15').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    measured_sources = [
        Path(__file__), ROOT / 'scripts/custom_tasks/keye15_rgb_efficiency_zenith.sh',
        *(ROOT / 'scripts' / name for name in source_files('keye15')),
        ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
        ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='Keye-VL-1.5-8B', modality='RGB', accepted_rgb_root=str(HISTORY),
        accepted_rgb_protocol_sha256=sha256(ACCEPTED), checkpoint_manifest_sha256=sha256(CHECKPOINT / 'integrity_verified.json'),
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in measured_sources},
        execution='one native Keye model load; 20 image-disjoint train warmups; full FLIR/test timing; same loaded model fixed test index0 profile; no reload or extra warmup',
        measurement_boundary='RGB file decode outside timer; native processor, H2D, Keye generation and output parsing inside; CUDA synchronized; IoU and writes outside',
        prompt=accepted['task_template'], expression_policy='verbatim', mode_control='/no_think',
        generation=accepted['spec']['generation'], coordinate_policy=accepted['spec']['coordinates'],
        single_box_policy=accepted['single_box_policy'], warmup_count=WARMUP, test_count=REQUESTS,
        batch_size=1, concurrency=1, nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        gmac_policy='fixed FLIR/test index0 only; supported profiler operators; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={DATASET: annotation_hashes}, environment=accepted['versions']))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        sampler.set_phase('model_load')
        started = time.perf_counter()
        runtime = KeyeRuntime(CHECKPOINT, 'cuda:0')
        torch.cuda.synchronize()
        unique = {id(parameter): parameter for parameter in runtime.model.parameters()}
        parameters = sum(parameter.numel() for parameter in unique.values())
        execution = dict(pid=os.getpid(), model_load_count=1, parameter_count=parameters,
                         parameter_count_b=parameters / 1e9, model_class=type(runtime.model).__name__,
                         model_dtype=str(runtime.model.dtype), attention=runtime.model.config._attn_implementation,
                         loading=json_safe(runtime.loading), load_seconds=time.perf_counter() - started,
                         gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid)
        atomic_json(output / 'runtime.json', execution)

        stage = 'warmup'; sampler.set_phase(stage); warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(runtime, index, record, split='train')
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
                if done % WARMUP == 0:
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        stage = 'measure'; sampler.set_phase(stage); measure_started = time.perf_counter(); measured = []
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(test, 1):
                row = request(runtime, index, record, split='test', timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == REQUESTS:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/done:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/done:.2f} '
                          f'invalid={sum(item["pred_xyxy"] is None for item in measured)} '
                          f'elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)
        wall = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished'); sampler.stop(); nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(item) + '\n' for item in sampler.samples)
            stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**execution, wall_seconds=wall,
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved()),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        profile = request(runtime, index, record, split='test', profile=True)
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        profile.update(**execution, fixed_sample=PROFILE_SAMPLE, model_reused=True, model_reloaded=False, extra_warmup=False)
        computed = single_sample_summary([profile]); computed.update(profile)
        atomic_json(output / 'profile_summary.json', computed)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error), complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
