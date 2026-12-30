#!/usr/bin/env python3
"""One-load efficiency session for the retained, corrected DeepEyes RGB run."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
import rec_evaluation as baseline
import deepeyes_runtime as native
from deepeyes_rgb_efficiency_runtime import Runtime, assert_native_parity, image_tensor_parity
from rec_prompts_and_boxes import SPECS, TASK_TEMPLATE, task_prompt
from verify_mllm_zero_shot import box_iou_float32
sha256 = baseline.sha
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_compat import verify_evaluator
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

SAVED_RGB = ROOT / 'runs/custom_official_rgb/deepeyes/full'
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
PINNED_PACKAGES = {'torch': '2.8.0', 'transformers': '4.51.3', 'Pillow': '12.3.0',
                   'flash_attn': '2.8.3.post2', 'accelerate': '1.10.1', 'numpy': '2.2.6'}
MODEL = ROOT / 'checkpoints/deepeyes-7b'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def environment():
    import transformers
    versions = {name: importlib.metadata.version(name) for name in PINNED_PACKAGES}
    if versions != PINNED_PACKAGES or torch.__version__ != '2.8.0+cu128' or transformers.__version__ != '4.51.3':
        raise ValueError(f'Accepted DeepEyes dependencies changed: {versions}; imported Torch={torch.__version__}')
    expected = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).absolute() != expected or not sys.flags.no_site:
        raise ValueError(f'Use the original interpreter with -S: {expected}')
    return dict(packages=versions, python=sys.version, executable=sys.executable,
                torch_file=torch.__file__, transformers_file=transformers.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                torch_threads=torch.get_num_threads(), sys_path=sys.path,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark)


def matches_spec(spec):
    if spec == SPECS['deepeyes']:
        return True
    # The archived specification has a different description of the same
    # processed-pixel coordinates. Accept only that exact prior specification.
    data = json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest() == 'a16c651ed49fd827725450ed425798750babcd876e5923fa5b8c8cffa96db5bb'


def plan():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    if (accepted['model_key'] != 'deepeyes' or accepted['modality'] != 'RGB'
            or accepted['limit'] is not None or accepted['expression_policy'] != 'verbatim'
            or accepted['task_template'] != TASK_TEMPLATE or not matches_spec(accepted['spec'])
            or accepted['single_box_policy'] != 'exactly one valid FINAL box; otherwise miss; no union/no GT selection'):
        raise ValueError('Accepted corrected DeepEyes RGB protocol differs')
    verify_evaluator('deepeyes', accepted['source_sha256'], baseline.source_files('deepeyes'), prefix='scripts')
    if sha256(MODEL / 'integrity_verified.json') != accepted['checkpoint_manifest_sha256']:
        raise ValueError('Pinned checkpoint manifest changed')
    complete = json.loads((SAVED_RGB/'complete.json').read_text())
    if not complete['complete'] or complete['records'] != 51164 or complete.get('protocol_sha256', complete.get('merged_protocol_sha256')) != sha256(SAVED_RGB/'protocol.json'):
        raise ValueError('Accepted corrected RGB results incomplete')
    records = {}
    for split in ('train', 'test'):
        path = DATA / 'ref_data_shuffled' / DATASET / f'{DATASET}_{split}.pth'
        if sha256(path) != accepted['annotations_sha256'][f'{DATASET}/{split}']:
            raise ValueError(f'FLIR/{split} annotation checksum changed')
        records[split] = torch.load(path, map_location='cpu', weights_only=False)
    if len(records['test']) != REQUESTS:
        raise ValueError('FLIR/test must contain 2104 requests')
    test_names = {str(row[0]) for row in records['test']}
    selected = [(i, row) for i, row in enumerate(records['train']) if str(row[0]) not in test_names][:WARMUP]
    if len(selected) != WARMUP:
        raise ValueError('20 image-disjoint training warmups unavailable')
    def prepare(split, items):
        output = []
        for index, record in items:
            identity = baseline.identity(record, index, 'RGB')
            identity.update(dataset=DATASET, split=split,
                sample_seed=baseline.seed_for('deepeyes', DATASET, split, index, str(record[3])))
            path = baseline.image_path(DATA/'image_data', identity['filename'], 'RGB')
            output.append((identity, path))
        return output
    warmup, test = prepare('train', selected), prepare('test', enumerate(records['test']))
    history = baseline.cached_rows(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError('Accepted RGB test predictions incomplete')
    for (identity, _), row in zip(test, history):
        if any(row.get(k) != v for k,v in identity.items() if k not in ('dataset', 'split')):
            raise ValueError(f'Original RGB identity differs: {identity["index"]}')
        if row['query'] != task_prompt(identity['caption']):
            raise ValueError(f'Original RGB prompt differs: {identity["index"]}')
        decoded = native.parse_boxes(row['response'], *row['original_size'], *row['processed_size'])
        if any(decoded[k] != row[k] for k in decoded):
            raise ValueError(f'Accepted corrected parser differs: {identity["index"]}')
    validate_profile_sample(test[0][0])
    return accepted, warmup, test, history


def read_image(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def infer(runtime, image, path, identity):
    # Exactly the retained make_runtime adapter's per-request seed, before native inference.
    torch.manual_seed(identity['sample_seed'])
    torch.cuda.manual_seed(identity['sample_seed'])
    return runtime(image, path, identity['caption'])


def iou(pred, gt):
    return float(box_iou_float32(pred, gt)) if pred is not None else 0.


def parameters(model):
    unique = {id(value): value for value in model.parameters()}
    dtypes = Counter()
    for value in unique.values():
        dtypes[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtypes), scope='whole native DeepEyes Qwen2.5-VL: vision, merger and language model')


def progress(stage, done, count, started):
    if done % 20 == 0 or done == count:
        print(f'{stage}: {done}/{count} elapsed={time.perf_counter()-started:.1f}s', flush=True)


def profile_request(runtime, image, path, identity):
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            with_flops=True, record_shapes=False, profile_memory=False) as profiler:
        result = infer(runtime, image, path, identity)
        torch.cuda.synchronize()
    counted, omitted = Counter(), Counter()
    for event in profiler.key_averages():
        if event.flops and event.key in MAC_OPERATORS:
            counted[event.key] += int(event.flops)
        elif not event.flops:
            omitted[event.key] += int(event.count)
    flops = sum(counted.values())
    return dict(result, status='partial' if flops else 'no_supported_mac_estimate',
                gmacs=flops / 2e9 if flops else None, gflops=flops / 1e9 if flops else None,
                generated_tokens=result['output_tokens'],
                profiler_flops_by_operator=dict(counted), profiler_ops_without_flop_estimate=dict(omitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    # Original launcher sets OMP_NUM_THREADS=4; no inference flag is changed here.
    packages = environment()
    accepted, warmup, test, history = plan()
    print(f'Preflight: DeepEyes RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'native processor BF16 FA2 greedy1024; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for formal efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'deepeyes').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh output directory under {allowed}')
    parity = assert_native_parity()
    # The accepted RGB evaluator checks this pinned manifest and asset presence.
    for name in json.loads((MODEL/'integrity_verified.json').read_text())['sha256']:
        if not (MODEL/name).is_file(): raise FileNotFoundError(MODEL/name)
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources = [Path(__file__), ROOT/'scripts/custom_tasks/deepeyes_rgb_efficiency_zenith.sh',
        ROOT/'scripts/deepeyes_rgb_efficiency_bootstrap.py', ROOT/'scripts/deepeyes_rgb_efficiency_runtime.py',
        ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
        ROOT/'scripts/rgb_efficiency_support.py', ROOT/'scripts/rgb_efficiency_single_sample.py',
        *(ROOT/'scripts'/name for name in baseline.source_files('deepeyes'))]
    atomic_json(output / 'protocol.json', dict(
        method='DeepEyes-7B', modality='RGB', accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB/'protocol.json'), accepted_inference_protocol=accepted,
        environment=packages, source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        native_runtime='deepeyes_runtime.Runtime; original constructor/body; disk image delivery outside timer',
        native_ast_parity=parity, diagnostic_only=diagnostic, requested_test_size=count, formal_test_size=REQUESTS,
        warmup_requests=WARMUP, batch_size=1, concurrency=1, repetitions=1,
        warmup_policy='first20 train requests whose image filenames are absent from all FLIR/test',
        execution='load once; warm up once; save all timing/VRAM; same model profiles fixed index0; no reload or extra warmup',
        timing='decoded original RGB and verbatim expression through original per-sample seed/processor/generate/parser; CUDA sync; disk decode/IoU/serialization excluded',
        nvml_target_interval_ms=10, nvml_process_enforcement=False, gmac_workload=PROFILE_POLICY,
        gmac_policy='single-sample PARTIAL supported matrix/convolution; 1GMAC=1e9MAC; 1MAC=2FLOPs; not test-set mean'))
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        torch.cuda.set_device('cuda:0')
        start = time.perf_counter()
        runtime = Runtime(MODEL, 'cuda:0', ROOT)
        saved_loading = json.loads((SAVED_RGB/'loading_info.json').read_text())
        if runtime.loading != saved_loading: raise ValueError('Accepted DeepEyes model/processor/loading changed')
        torch.cuda.synchronize()
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=time.perf_counter()-start, loading=runtime.loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        comparisons = []
        for identity, path in (warmup[0], test[0]):
            shapes = image_tensor_parity(runtime, path, read_image(path), identity['caption'])
            comparisons.append(dict(identity, tensor_shapes=shapes))
        atomic_json(output / 'input_parity.json', dict(
            **parity, native_processor_tensors_equal=True,
            tensor_comparisons=comparisons))

        stage = 'warmup'
        sampler.set_phase(stage)
        start = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(warmup, 1):
                result = infer(runtime, read_image(path), path, identity)
                torch.cuda.synchronize()
                append_row(stream, dict(identity, **result))
                progress(stage, done, WARMUP, start)

        stage = 'measured'
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler.set_phase(stage)
        measured = []
        start = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:count], 1):
                image = read_image(path)
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                result = infer(runtime, image, path, identity)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-begin) / 1e9
                row = dict(identity, **result, width=image.width, height=image.height,
                           request_seconds=elapsed, iou=iou(result['pred_xyxy'], identity['gt_xyxy']))
                append_row(stream, row)
                measured.append(row)
                progress(stage, done, count, start)
        measured_wall = time.perf_counter()-start
        sampler.set_phase('measure_finished')
        sampler.stop()
        memory = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
            stream.writelines(json.dumps(row)+'\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**execution, complete_formal_result=not diagnostic and not memory['sampling_errors'],
                       stage_wall_seconds=measured_wall, pytorch_peak_memory=peaks, nvml=memory,
                       historical_rgb_differences={key: [i for i, (row, old) in enumerate(zip(measured, history))
                                                   if row.get(key) != old.get(key)]
                                                   for key in ('query', 'rendered_chat_prompt', 'response', 'pred_xyxy')})
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Saved timing/VRAM before GMACs: {output / "measure_summary.json"}', flush=True)

        stage = 'profile'
        profiled = []
        start = time.perf_counter()
        with (output / 'profile_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:PROFILE_REQUESTS], 1):
                validate_profile_sample(identity)
                image = read_image(path)
                result = profile_request(runtime, image, path, identity)
                row = dict(identity, **result, width=image.width, height=image.height,
                           input_shapes=result['processor_tensor_shapes'])
                append_row(stream, row)
                profiled.append(row)
                progress(stage, done, PROFILE_REQUESTS, start)
        compute = single_sample_summary(profiled)
        compute.update(**execution, complete_formal_result=not diagnostic and compute['complete_workload'],
                       stage_wall_seconds=time.perf_counter()-start,
                       prediction_differences_from_measure=[i for i, (row, old) in enumerate(zip(profiled, measured))
                           if any(row.get(key) != old.get(key) for key in ('query', 'rendered_chat_prompt', 'response', 'pred_xyxy'))])
        atomic_json(output / 'profile_summary.json', compute)
        print(f'Saved single-sample partial-coverage GMACs: {output / "profile_summary.json"}', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(
            error=repr(error), traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()
        lock.close()


if __name__ == '__main__':
    main()
