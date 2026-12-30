#!/usr/bin/env python3
"""One-process OneVision-2 RGB efficiency run on complete FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import torch

from datasets.rgbt_grounding import split_path
from evaluate_youtuvl_zenith import gt_box, resolve_image
from onevision2_integrity_zenith import SPECS, sha256, verify
from onevision2_runtime_zenith import DECODE, PROMPTS, Runtime, sample_seed
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_DATA = DATA / 'image_data'
SPLIT_ROOT = DATA / 'ref_data_shuffled'
HISTORY = ROOT / 'runs/custom_official_rgb/onevision2/full'
ACCEPTED = ROOT / 'configs/efficiency/onevision2.json'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
EXPECTED_VERSIONS = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '5.9.0',
                     'accelerate': '1.10.1', 'safetensors': '0.8.0', 'Pillow': '12.3.0'}


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL row: {path}')
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'Expected JSON objects in {path}')
    return rows


def environment():
    expected_python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured OneVision-2 Python: {expected_python}')
    actual = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    if actual != EXPECTED_VERSIONS or torch.__version__.split('+')[0] != EXPECTED_VERSIONS['torch']:
        raise ValueError(f'OneVision-2 RGB dependency versions differ: expected {EXPECTED_VERSIONS}, got {actual}; '
                         f'torch runtime={torch.__version__}')
    import transformers
    import flash_attn
    return dict(packages=actual, flash_attn=importlib.metadata.version('flash-attn'),
                executable=sys.executable, python=sys.version, torch=torch.__version__,
                transformers_file=transformers.__file__, flash_attn_file=flash_attn.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def validate_history(accepted, test):
    rows = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(rows) != REQUESTS:
        raise ValueError(f'Accepted OneVision-2 RGB history incomplete: {len(rows)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, rows)):
        seed = sample_seed('onevision2', DATASET, 'test', index, record[0], str(record[3]))
        gt = gt_box(record)
        if any(row.get(key) != value for key, value in dict(
                index=index, filename=record[0], caption=str(record[3]), gt_xyxy=gt,
                seed=seed).items()):
            raise ValueError(f'Accepted OneVision-2 RGB history identity mismatch at FLIR/test/{index}')
        box = row.get('pred_xyxy')
        expected_iou = box_iou_float32(box, gt) if box is not None else 0.0
        if abs(float(row.get('iou', -1)) - expected_iou) > 1e-6:
            raise ValueError(f'Accepted OneVision-2 RGB history IoU mismatch at FLIR/test/{index}')
    return rows


def load_plan():
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(HISTORY, ACCEPTED)
    expected_spec = SPECS['onevision2']
    for key, value in expected_spec.items():
        if accepted.get(key) != value:
            raise ValueError(f'Accepted OneVision-2 model identity differs: {key}')
    if accepted.get('limit') is not None or accepted.get('num_shards') != 1 or accepted.get('shard_id') != 0:
        raise ValueError('Accepted OneVision-2 RGB history is not a complete unsharded run')
    if accepted.get('decoding') != DECODE['onevision2'] or accepted.get('prompt') != PROMPTS['onevision2']:
        raise ValueError('Current OneVision-2 runtime prompt/decoding differs from accepted RGB')
    if accepted.get('versions') != EXPECTED_VERSIONS:
        raise ValueError('Accepted OneVision-2 RGB environment differs from efficiency environment')
    for name, digest in accepted['source_sha256'].items():
        path = ROOT / 'scripts' / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Accepted OneVision-2 source hash mismatch: {name}')

    checkpoint = ROOT / 'checkpoints' / expected_spec['directory']
    integrity = verify('onevision2', checkpoint, ROOT)
    if integrity != accepted['integrity']:
        raise ValueError('OneVision-2 checkpoint integrity differs from accepted RGB')
    versions = environment()
    train_path = split_path(SPLIT_ROOT, DATASET, 'train')
    test_path = split_path(SPLIT_ROOT, DATASET, 'test')
    train_hash, test_hash = sha256(train_path), sha256(test_path)
    if (accepted['annotations'][f'{DATASET}/train'] != train_hash
            or accepted['annotations'][f'{DATASET}/test'] != test_hash):
        raise ValueError('OneVision-2 FLIR train/test annotations differ from accepted RGB')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} OneVision-2 FLIR/test requests, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not choose 20 image-disjoint FLIR/train warmup requests')
    for _, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError('Empty OneVision-2 FLIR expression')
        resolve_image(IMAGE_DATA, record[0])
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    history_rows = validate_history(accepted, test)
    return accepted, versions, checkpoint, train_path, test_path, warmup, list(enumerate(test)), history_rows


def request(runtime, record, index, device, split='test', timed=False, profile=False):
    started = time.perf_counter_ns() if timed else None
    image_path = resolve_image(IMAGE_DATA, record[0])
    from PIL import Image
    with Image.open(image_path) as image:
        width, height = image.size
    seed = sample_seed('onevision2', DATASET, split, index, record[0], str(record[3]))
    gt = gt_box(record)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(image_path, str(record[3]), seed)
            torch.cuda.synchronize(device)
        result.update(count_profile_ops(trace))
    else:
        result = runtime(image_path, str(record[3]), seed)
        torch.cuda.synchronize(device)
    elapsed = (time.perf_counter_ns() - started) / 1e9 if timed else None
    box = result['pred_xyxy']
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               width=width, height=height, gt_xyxy=gt)
    row.update(result)
    row.update(iou=box_iou_float32(box, gt) if box is not None else 0.0,
               invalid=box is None)
    if timed:
        row['request_seconds'] = elapsed
    return row


def count_profile_ops(trace):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(2026)
    accepted, versions, checkpoint, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: LLaVA-OneVision-2 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; official BF16/FA2/native processor/greedy256; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one CUDA GPU; count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/onevision2').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)

    source_paths = [Path(__file__), ROOT / 'scripts/onevision2_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/custom_tasks/onevision2_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_onevision2_zenith.py',
                    ROOT / 'scripts/onevision2_runtime_zenith.py', ROOT / 'scripts/onevision2_integrity_zenith.py',
                    ROOT / 'scripts/onevision2_bootstrap_zenith.py', ROOT / 'scripts/evaluate_youtuvl_zenith.py',
                    ROOT / 'scripts/rexseek_resume.py', ROOT / 'scripts/verify_mllm_zero_shot.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='LLaVA-OneVision-2-8B-Instruct', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        accepted_rgb_evaluator_sha256=accepted['source_sha256']['evaluate_onevision2_zenith.py'],
        accepted_rgb_runtime_sha256=accepted['source_sha256']['onevision2_runtime_zenith.py'],
        model=accepted['repo'], revision=accepted['revision'], checkpoint_integrity=accepted['integrity'],
        environment=versions, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        execution='one official Runtime/model load; 20 image-disjoint FLIR/train warmups; '
                  'all FLIR/test requests timed and saved; reuse the same model for fixed FLIR/test index0 GMAC profile; '
                  'no model reload, reseeding policy changes, or extra warmup',
        measurement_boundary='same official RGB request path: resolve/read original image, native processor, '
                             'per-sample SHA256 seed, BF16 FlashAttention2 greedy256 generate, native parser; '
                             'CUDA synchronized; IoU and JSON writes excluded',
        preprocessing=accepted['preprocessing'], prompt=accepted['prompt'], decoding=accepted['decoding'],
        coordinate_policy=accepted['coordinate_policy'], precision='BF16', attention='flash_attention_2',
        seed_policy=accepted['seed'], warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose image is absent from complete FLIR/test',
        batch_size=1, concurrency=1, invalid_policy=accepted['task_interface'],
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}))

    if args.smoke_only:
        runtime = None
        sampler = NvmlSampler()
        sampler_closed = False
        try:
            sampler.start()
            sampler.set_phase('smoke_load')
            runtime = Runtime('onevision2', checkpoint, 'cuda:0')
            torch.cuda.synchronize(device)
            sampler.set_phase('smoke_inference')
            first = request(runtime, test[0][1], 0, device)
            profile = request(runtime, test[0][1], 0, device, profile=True)
            profile_summary = single_sample_summary([profile])
            sampler.stop()
            nvml = sampler.summary()
            sampler.close()
            sampler_closed = True
            result = dict(gpu=torch.cuda.get_device_name(0), runtime_loading=runtime.loading,
                          first_request_valid=not first['invalid'],
                          first_request_pred_xyxy=first['pred_xyxy'],
                          matches_accepted_rgb=(first['pred_xyxy'] == history[0].get('pred_xyxy')
                                                and first.get('response') == history[0].get('response')),
                          profile_success=profile_summary['successfully_traced'],
                          profile_gmacs=profile.get('gmacs'), nvml=nvml)
            atomic_json(output / 'smoke_summary.json', result)
            print(f"OneVision-2 GPU smoke passed: {result['gpu']}; "
                  f"strict_missing={len(runtime.loading['loading_info'].get('missing_keys', []))}; "
                  f"strict_unexpected={len(runtime.loading['loading_info'].get('unexpected_keys', []))}; "
                  f"valid_box={result['first_request_valid']}; "
                  f"matches_accepted_rgb={result['matches_accepted_rgb']}; "
                  f"fixed_sample_gmac_status=1/{result['profile_success']}; "
                  f"gmacs={result['profile_gmacs']}", flush=True)
        except BaseException as error:
            atomic_json(output / 'smoke_failure.json', dict(error=repr(error),
                        traceback=traceback.format_exc()))
            raise
        finally:
            if not sampler_closed:
                try:
                    sampler.stop()
                finally:
                    sampler.close()
        return

    sampler = NvmlSampler()
    sampler_closed = False
    runtime = None
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = Runtime('onevision2', checkpoint, 'cuda:0')
        torch.cuda.synchronize(device)
        model = runtime.model
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='native model.parameters() count',
                            model_class=type(model).__name__, model_dtype=str(model.dtype),
                            checkpoint_loading=runtime.loading, gpu=torch.cuda.get_device_name(0),
                            gpu_uuid=sampler.uuid, load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(runtime, record, index, device, split='train')
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % WARMUP == 0:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUP} '
                          f'elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'
        sampler.set_phase(stage)
        measured = []
        measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(test, 1):
                row = request(runtime, record, index, device, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == REQUESTS:
                    os.fsync(stream.fileno())
                    invalid = sum(item['invalid'] for item in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/done:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/done:.2f} '
                          f'invalid={invalid} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(sample, allow_nan=False) + '\n' for sample in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        invalid_count = sum(row['invalid'] for row in measured)
        sample_peak_allocated = max(row['sample_peak_allocated_bytes'] for row in measured)
        sample_peak_reserved = max(row['sample_peak_reserved_bytes'] for row in measured)
        summary.update(**runtime_info, wall_seconds=wall, invalid=invalid_count,
                       invalid_rate=invalid_count / len(measured),
                       pytorch_peak_memory=dict(allocated_bytes=sample_peak_allocated,
                                                reserved_bytes=sample_peak_reserved,
                                                aggregation='max of native per-request peaks'),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        profile = request(runtime, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'pred_xyxy', 'seed')})
        profile_summary = single_sample_summary([profile])
        profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error),
                    traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
