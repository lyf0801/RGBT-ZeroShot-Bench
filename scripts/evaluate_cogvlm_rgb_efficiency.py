#!/usr/bin/env python3
"""One-load efficiency session for the retained, case-preserving CogVLM RGB run."""
import argparse
from collections import Counter
import fcntl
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
import cogvlm_groma_evaluation as baseline
import cogvlm_groma_runtime as native
from cogvlm_groma_runtime import CogVLM as Runtime, COGVLM_PROMPT, sha256
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_compat import verify_evaluator
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

SAVED_RGB = ROOT / 'runs/custom_official_rgb/cogvlm/full'
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
PINNED_PACKAGES = {
    'torch': '2.3.1+cu121', 'torchvision': '0.18.1', 'transformers': '4.33.2',
    'accelerate': '0.24.1', 'tokenizers': '0.13.3', 'sentencepiece': '0.2.0',
    'numpy': '1.26.0', 'Pillow': '12.0.0', 'safetensors': '0.7.0',
    'einops': '0.8.1', 'xformers': '0.0.27', 'huggingface-hub': '0.36.2'}
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def environment():
    import transformers
    versions = {name: importlib.metadata.version(name) for name in PINNED_PACKAGES}
    if versions != PINNED_PACKAGES:
        raise ValueError(f'Original CogVLM RGB dependency versions differ: {versions}')
    saved = json.loads((SAVED_RGB / 'runtime.json').read_text())
    if torch.__version__ != saved['torch'] or transformers.__version__ != versions['transformers']:
        raise ValueError('Imported Torch/Transformers differ from accepted native environment')
    expected_python = ROOT / '.venvs/cogvlm/bin/python'
    if Path(sys.executable).absolute() != expected_python:
        raise ValueError(f'Use the original dedicated CogVLM interpreter: {expected_python}')
    return dict(packages=versions, python=sys.version, executable=sys.executable,
                torch_file=torch.__file__, transformers_file=transformers.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                torch_threads=torch.get_num_threads(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark)


def valid_result(result):
    """Same post-forward first-box validity guard as the retained RGB evaluator."""
    pred = result.get('pred_xyxy')
    if pred is not None and (len(pred) != 4 or not all(math.isfinite(float(x)) for x in pred)
                            or pred[2] <= pred[0] or pred[3] <= pred[1]):
        result['raw_invalid_pred_xyxy'], result['pred_xyxy'] = pred, None
        result['parse_error'] = 'nonfinite_or_degenerate_first_box'
    return result


def decode_saved(raw, width, height):
    boxes = [list(map(int, x)) for x in re.findall(
        r'\[\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\]?', raw)]
    candidates = [[max(0., min(float(width if i % 2 == 0 else height),
                              value * (width if i % 2 == 0 else height) / 1000))
                   for i, value in enumerate(box)] for box in boxes]
    return valid_result(dict(normalized_boxes=boxes, candidate_boxes=candidates,
                             pred_xyxy=candidates[0] if candidates else None))


def plan():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    if (accepted['model'] != 'cogvlm' or accepted['modality'] != 'RGB'
            or accepted['limit'] is not None or accepted['seed'] != 2026
            or accepted['batch_size'] != 1 or accepted['expression_case'] != 'preserved'
            or accepted['task_prompt'] != COGVLM_PROMPT
            or accepted['native_contract'] != 'official caption2box template, base chat, 490/BF16, greedy max_new_tokens128; first emitted integer1000 box'):
        raise ValueError('Retained CogVLM RGB inference protocol differs; audit before measuring')
    verify_evaluator('cogvlm', accepted['source_sha256'], baseline.source_files('cogvlm'))
    if native.checkpoint_identity('cogvlm') != accepted['checkpoint']:
        raise ValueError('Native model/tokenizer provenance changed')
    if Runtime is not native.CogVLM:
        raise ValueError('Efficiency must directly use the accepted native class without a replacement')
    records = {}
    for split in ('train', 'test'):
        path = DATA / 'ref_data_shuffled' / DATASET / f'{DATASET}_{split}.pth'
        if sha256(path) != accepted['annotations'][f'{DATASET}/{split}']:
            raise ValueError(f'FLIR/{split} annotation checksum changed')
        records[split] = torch.load(path, map_location='cpu', weights_only=False)
    if len(records['test']) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} test requests')
    test_names = {str(row[0]) for row in records['test']}
    selected = [(i, row) for i, row in enumerate(records['train'])
                if str(row[0]) not in test_names][:WARMUP]
    if len(selected) != WARMUP:
        raise ValueError('20 image-disjoint training warmups unavailable')
    image_root = DATA / 'image_data/rgbtvg/rgbtvg-images/all'

    def prepare(split, items):
        output = []
        for index, record in items:
            identity = baseline.identity(DATASET, split, index, record, 'RGB')
            identity['caption'] = identity['input_phrase']
            if not identity['caption'].strip():
                raise ValueError(f'Empty expression: {split}:{index}')
            path = baseline.image_path(image_root, str(record[0]), 'RGB', ROOT.parents[1])
            output.append((identity, path))
        return output

    warmup = prepare('train', selected)
    test = prepare('test', enumerate(records['test']))
    expected = [{key: value for key, value in identity.items() if key != 'caption'}
                for identity, _ in test]
    history = baseline.read_rows(SAVED_RGB / DATASET / 'test_predictions.jsonl',
                                 expected, [None] * REQUESTS, 'cogvlm')
    if len(history) != REQUESTS:
        raise ValueError('Retained full RGB test predictions are incomplete')
    for row in history:
        if row['prompt'] != COGVLM_PROMPT.format(expression=row['input_phrase']):
            raise ValueError(f'Historical original-case prompt mismatch: {row["index"]}')
        decoded = decode_saved(row['raw_answer'], row['width'], row['height'])
        if any(decoded.get(key) != row.get(key)
               for key in ('normalized_boxes', 'candidate_boxes', 'pred_xyxy')):
            raise ValueError(f'Historical native parser mismatch: {row["index"]}')
    validate_profile_sample(test[0][0])
    return accepted, warmup, test, history


def read_image(path):
    return baseline.load_image(path, 'RGB')[0]


def input_parity(runtime, path, image, caption):
    """The same native processor/tokenizer receives exactly equal original RGB pixels."""
    with Image.open(path) as source:
        reference = source.convert('RGB')
    if reference.size != image.size or reference.tobytes() != image.tobytes():
        raise ValueError('Decoded RGB pixels differ from retained native input')
    kwargs = dict(query=COGVLM_PROMPT.format(expression=caption), history=[], template_version='base')
    original = runtime.model.build_conversation_input_ids(runtime.tokenizer, images=[reference], **kwargs)
    current = runtime.model.build_conversation_input_ids(runtime.tokenizer, images=[image], **kwargs)
    if original.keys() != current.keys():
        raise ValueError('Native conversation keys changed')
    shapes = {}

    def compare(a, b, key):
        if isinstance(a, torch.Tensor):
            if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or not torch.equal(a, b):
                raise ValueError(f'Native input tensor differs: {key}')
            shapes[key] = list(a.shape)
        elif isinstance(a, (tuple, list)):
            if type(a) is not type(b) or len(a) != len(b):
                raise ValueError(f'Native processor collection differs: {key}')
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f'{key}.{i}')
        elif a != b:
            raise ValueError(f'Native input value differs: {key}')

    for key in original:
        compare(original[key], current[key], key)
    return shapes


def parameters(model):
    unique = {id(value): value for value in model.parameters()}
    dtypes = Counter()
    for value in unique.values():
        dtypes[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtypes), scope='whole native CogVLM: EVA vision, GLU projector, language model')


def progress(stage, done, count, started):
    if done % 20 == 0 or done == count:
        print(f'{stage}: {done}/{count} elapsed={time.perf_counter()-started:.1f}s', flush=True)


def profile_request(runtime, image, caption):
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            with_flops=True, record_shapes=False, profile_memory=False) as profiler:
        result = runtime(image, caption)
        torch.cuda.synchronize()
    counted, omitted = Counter(), Counter()
    for event in profiler.key_averages():
        if event.flops and event.key in MAC_OPERATORS:
            counted[event.key] += int(event.flops)
        elif not event.flops:
            omitted[event.key] += int(event.count)
    flops = sum(counted.values())
    return dict(valid_result(result), status='partial' if flops else 'no_supported_mac_estimate',
                gmacs=flops / 2e9 if flops else None, gflops=flops / 1e9 if flops else None,
                generated_tokens=None, generated_tokens_note='accepted runtime does not return token count; generate is not patched',
                profiler_flops_by_operator=dict(counted), profiler_ops_without_flop_estimate=dict(omitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    torch.set_num_threads(4)  # same setting as the retained full RGB evaluator
    packages = environment()
    accepted, warmup, test, history = plan()
    print(f'Preflight: CogVLM RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'native490 BF16 greedy128; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for formal efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'cogvlm').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh output directory under {allowed}')
    native.verify_weights('cogvlm')
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources = [Path(__file__), ROOT / 'scripts/custom_tasks/cogvlm_rgb_efficiency_zenith.sh',
               *(ROOT / name for name in baseline.source_files('cogvlm')),
               ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
               ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='CogVLM-grounding-generalist-17B', modality='RGB',
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB / 'protocol.json'), accepted_inference_protocol=accepted,
        environment=packages, source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        native_runtime='cogvlm_groma_runtime.CogVLM, used directly without copying or subclassing',
        diagnostic_only=diagnostic, requested_test_size=count, formal_test_size=REQUESTS,
        warmup_requests=WARMUP, batch_size=1, concurrency=1, repetitions=1,
        warmup_policy='first20 train requests whose image filenames are absent from all FLIR/test',
        execution='load once; warm up once; save all timing/VRAM; same model profiles fixed index0; no reload or extra warmup',
        timing='original decoded RGB PIL and original expression through native processor/generate/parser; synchronized CUDA; disk decoding/IoU/serialization excluded',
        nvml_target_interval_ms=10, nvml_process_enforcement=False, gmac_workload=PROFILE_POLICY,
        gmac_policy='partial supported matrix/convolution ops; 1GMAC=1e9MAC; 1MAC=2FLOPs; never label single-sample estimate a test-set mean'))
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        torch.manual_seed(accepted['seed'])
        torch.cuda.set_device('cuda:0')
        torch.cuda.manual_seed(accepted['seed'])
        start = time.perf_counter()
        runtime = Runtime('cuda:0')
        torch.cuda.synchronize()
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=time.perf_counter()-start, loading=runtime.loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        comparisons = []
        for identity, path in (warmup[0], test[0]):
            shapes = input_parity(runtime, path, read_image(path), identity['caption'])
            comparisons.append(dict(identity, tensor_shapes=shapes))
        atomic_json(output / 'input_parity.json', dict(
            native_class_used_directly=Runtime is native.CogVLM, native_processor_tensors_equal=True,
            tensor_comparisons=comparisons))

        stage = 'warmup'
        sampler.set_phase(stage)
        start = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(warmup, 1):
                result = valid_result(runtime(read_image(path), identity['caption']))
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
                result = runtime(image, identity['caption'])
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-begin) / 1e9
                result = valid_result(result)
                row = dict(identity, **result, width=image.width, height=image.height,
                           request_seconds=elapsed, iou=baseline.iou(result['pred_xyxy'], identity['gt_xyxy']))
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
                                                   for key in ('prompt', 'raw_answer', 'pred_xyxy')})
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Saved timing/VRAM before GMACs: {output / "measure_summary.json"}', flush=True)

        stage = 'profile'
        profiled = []
        start = time.perf_counter()
        with (output / 'profile_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:PROFILE_REQUESTS], 1):
                validate_profile_sample(identity)
                image = read_image(path)
                result = profile_request(runtime, image, identity['caption'])
                row = dict(identity, **result, width=image.width, height=image.height,
                           input_shapes=dict(native_vision=result['processor_image_shape']))
                append_row(stream, row)
                profiled.append(row)
                progress(stage, done, PROFILE_REQUESTS, start)
        compute = single_sample_summary(profiled)
        compute.update(**execution, complete_formal_result=not diagnostic and compute['complete_workload'],
                       stage_wall_seconds=time.perf_counter()-start,
                       prediction_differences_from_measure=[i for i, (row, old) in enumerate(zip(profiled, measured))
                           if any(row.get(key) != old.get(key) for key in ('prompt', 'raw_answer', 'pred_xyxy'))])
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
