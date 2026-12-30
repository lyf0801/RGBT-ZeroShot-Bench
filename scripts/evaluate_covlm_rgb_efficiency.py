#!/usr/bin/env python3
"""One-model-session efficiency measurement of the retained native CoVLM RGB REC."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image

import evaluate_covlm_zenith as baseline
import covlm_runtime_zenith as native
from covlm_rgb_efficiency_runtime import Runtime, assert_native_parity, image_tensor_parity
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/covlm-2.8b'
SAVED_RGB = ROOT / 'runs/custom_official_rgb/covlm/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
RECORDED_RGB_PACKAGES = {'torch': '1.13.1+cu117', 'open-clip-torch': '2.20.0',
                         'timm': '0.9.12', 'tokenizers': '0.13.3'}
PACKAGES = tuple(RECORDED_RGB_PACKAGES) + ('torchvision', 'numpy', 'Pillow',
                                         'huggingface-hub', 'safetensors')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            value.update(block)
    return value.hexdigest()


def read_jsonl(path):
    result = []
    with path.open(encoding='utf8') as stream:
        for index, line in enumerate(stream):
            if not line.endswith('\n'):
                raise ValueError(f'Incomplete retained prediction: {path}:{index+1}')
            result.append(json.loads(line))
    return result


def environment(accepted):
    import transformers
    import torchvision
    import open_clip
    import timm
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    if accepted['runtime_versions'] != RECORDED_RGB_PACKAGES:
        raise ValueError('Retained native CoVLM RGB versions changed')
    if any(versions[name] != version for name, version in RECORDED_RGB_PACKAGES.items()):
        raise ValueError(f'Dependencies differ from retained CoVLM RGB: {versions}')
    if torch.__version__ != versions['torch'] or transformers.__version__ != '4.34.0.dev0':
        raise ValueError('Imported native Torch/CoVLM Transformers fork disagrees with RGB')
    expected_sources = {
        'torch': (torch, ROOT / '.venvs/lenna_zenith/runtime/torch'),
        'torchvision': (torchvision, ROOT / '.venvs/lenna_zenith/runtime/torchvision'),
        'transformers': (transformers, ROOT / 'vendor/CoVLM_zenith/transformers/src/transformers'),
        'open_clip': (open_clip, ROOT / '.venvs/covlm_zenith/runtime/open_clip'),
        'timm': (timm, ROOT / '.venvs/covlm_zenith/runtime/timm'),
        'numpy': (np, ROOT / '.venvs/lenna_zenith/runtime/numpy'),
        'PIL': (sys.modules['PIL'], ROOT / '.venvs/lenna_zenith/runtime/PIL')}
    for name, (module, directory) in expected_sources.items():
        if not Path(module.__file__).resolve().is_relative_to(directory.resolve()):
            raise ValueError(f'{name} imported from a different environment: {module.__file__}')
    python = ROOT.parents[1] / 'miniconda3/envs/pytorch2.3.1/bin/python3.10'
    if Path(sys.executable).absolute() != python or not sys.flags.no_site:
        raise ValueError('Use the exact native CoVLM RGB interpreter and -S startup')
    return dict(packages=versions, native_transformers_version=transformers.__version__,
                module_files={name: module.__file__ for name, (module, _) in expected_sources.items()},
                python=sys.version, executable=sys.executable, no_site=bool(sys.flags.no_site),
                torch_threads=torch.get_num_threads(), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                rng_policy='no explicit seed or sampled generation in original RGB evaluator; do not add reseeding')


def original_image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / filename
    if path.is_symlink():
        old = os.readlink(path)
        if old.startswith('../../'):
            relocated = ROOT.parents[1] / old[len('../../'):]
            if relocated.is_file():
                return relocated
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def historical_selection(row):
    response = row['response']
    boxes = response['native_boxes_xyxy_224']
    scores = response['native_scores']
    candidates = [[float(value) * (row['width'] if i % 2 == 0 else row['height']) / 224
                   for i, value in enumerate(box)] for box in boxes]
    kept = [i for i, score in enumerate(scores) if score >= scores[0] * .5] if scores else []
    losses = response['candidate_language_losses']
    if kept != response['retained_indices'] or len(losses) != len(kept):
        raise ValueError(f'Retained native gate/loss mismatch: {row["index"]}')
    chosen = kept[int(np.argmin(losses))] if losses and all(math.isfinite(v) for v in losses) else None
    prediction = candidates[chosen] if chosen is not None else None
    if prediction is not None and (not all(math.isfinite(v) for v in prediction)
                                  or prediction[2] <= prediction[0] or prediction[3] <= prediction[1]):
        prediction = None
    return dict(candidate_boxes=candidates, pred_xyxy=prediction, selected_index=chosen)


def plan():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    if (accepted['model'] != 'senfu/covlm-2.8b' or accepted['revision'] != baseline.REVISION
            or accepted['input_modality'] != 'RGB' or accepted['limit'] is not None
            or accepted['precision'] != 'official FP32 model + FP16 autocast; no weight quantization'
            or accepted['generation'] != dict(native_forward=True, nms_threshold=.45,
                                              detector_score_threshold=.01, language_reranking=True)):
        raise ValueError('Retained CoVLM native RGB inference contract changed')
    for field, name in (('evaluator_sha256', 'scripts/evaluate_covlm_zenith.py'),
                        ('runtime_sha256', 'scripts/covlm_runtime_zenith.py')):
        if sha256(ROOT / name) != accepted[field]:
            raise ValueError(f'Original CoVLM RGB source changed: {name}')
    parity = assert_native_parity()
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text())
    if accepted['checkpoint_integrity'] != integrity:
        raise ValueError('Original official CoVLM checkpoint identity changed')
    config = ROOT / 'checkpoints/covlm-pythia-2.8b-config'
    for key, name in (('tokenizer_sha256', 'tokenizer.json'), ('language_config_sha256', 'config.json')):
        if sha256(config / name) != accepted[key]:
            raise ValueError(f'Original CoVLM language/tokenizer file changed: {name}')
    for name, expected in accepted['official_source_verification']['files'].items():
        path = ROOT / 'vendor/CoVLM_zenith' / name
        raw = path.read_bytes()
        if hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() != expected:
            raise ValueError(f'Pinned official CoVLM vendor source changed: {name}')
    records = {}
    for split in ('train', 'test'):
        path = baseline.split_path(DATA / 'ref_data_shuffled', DATASET, split)
        if sha256(path) != accepted['annotations'][f'{DATASET}/{split}']:
            raise ValueError(f'FLIR/{split} annotation changed')
        records[split] = torch.load(path, map_location='cpu', weights_only=False)
    if len(records['test']) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test requests')
    test_names = {str(row[0]) for row in records['test']}
    selected = [(index, row) for index, row in enumerate(records['train'])
                if str(row[0]) not in test_names][:WARMUP]
    if len(selected) != WARMUP:
        raise ValueError('20 train warmups disjoint from all test images unavailable')

    def prepare(split, pairs):
        result = []
        for index, record in pairs:
            if not str(record[3]).strip():
                raise ValueError(f'Empty FLIR/{split} expression at {index}')
            identity = dict(dataset=DATASET, split=split, index=index, filename=str(record[0]),
                            caption=str(record[3]), gt_xyxy=baseline.gt_box(record))
            result.append((identity, original_image_path(str(record[0]))))
        return result

    warmup = prepare('train', selected)
    test = prepare('test', enumerate(records['test']))
    history = read_jsonl(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError('Retained CoVLM FLIR/test predictions incomplete')
    prefix = history[0]['prompt'].split('<|#object#|>')[0]
    if not prefix.endswith('<|#endofimage#|>') or prefix.count('<PAD>') != 256:
        raise ValueError('Native CoVLM 256 visual-slot prefix changed')
    for (identity, _), row in zip(test, history):
        if any(row.get(key) != identity[key] for key in ('index', 'filename', 'caption', 'gt_xyxy')):
            raise ValueError(f'Retained RGB request identity mismatch: {identity["index"]}')
        text = identity['caption'].rstrip('.').strip().replace('"', '').capitalize()
        if row['prompt'] != f'{prefix}<|#object#|>{text}<|#endofobject#|><|#visual#|>':
            raise ValueError(f'Retained author token prompt differs: {identity["index"]}')
        decoded = historical_selection(row)
        if (decoded['candidate_boxes'] != row['candidate_boxes'] or decoded['pred_xyxy'] != row['pred_xyxy']
                or decoded['selected_index'] != row['response']['selected_index']):
            raise ValueError(f'Retained author selection/scaling differs: {identity["index"]}')
        value = baseline.box_iou_float32(row['pred_xyxy'], identity['gt_xyxy']) if row['pred_xyxy'] else 0.
        if abs(value - row['iou']) > 1e-6:
            raise ValueError(f'Retained RGB IoU mismatch: {identity["index"]}')
    validate_profile_sample(test[0][0])
    return accepted, parity, warmup, test, history


def read_image(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def parameters(model):
    unique = {id(value): value for value in model.parameters()}
    by_dtype = Counter()
    for value in unique.values():
        by_dtype[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(by_dtype),
                scope='whole native CoVLM: CLIP vision, projector, Pythia, detector and ROI/language reranker')


def show(stage, done, count, start):
    if done % 20 == 0 or done == count:
        print(f'{stage}: {done}/{count} elapsed={time.perf_counter()-start:.1f}s', flush=True)


def profile_request(runtime, image, expression):
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            with_flops=True, record_shapes=False, profile_memory=False) as trace:
        result = runtime(image, expression)
        torch.cuda.synchronize()
    counted, other, omitted = Counter(), Counter(), Counter()
    for event in trace.key_averages():
        flops = int(event.flops or 0)
        if flops and event.key in MAC_OPERATORS:
            counted[event.key] += flops
        elif flops:
            other[event.key] += flops
        else:
            omitted[event.key] += int(event.count)
    total = sum(counted.values())
    return dict(result, status='partial' if total else 'no_supported_mac_estimate',
                gmacs=total / 2e9 if total else None, gflops=total / 1e9 if total else None,
                profiler_flops_by_operator=dict(counted), profiler_non_mac_flops_by_operator=dict(other),
                profiler_ops_without_flop_estimate=dict(omitted),
                generated_tokens=None, generated_tokens_note='native REC uses forward and language-loss scoring, not autoregressive generation',
                native_forward_calls_by_algorithm=1 + len(result['response']['retained_indices']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan-only', action='store_true')
    modes.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    accepted, parity, warmup, test, history = plan()
    packages = environment(accepted)
    print(f'Preflight: CoVLM RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'author224 FP32+FP16-autocast native REC/reranking; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'covlm').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh output directory under {allowed}')
    checkpoint = MODEL / 'checkpoint_15000.pt'
    if sha256(checkpoint) != accepted['checkpoint_integrity']['sha256'][checkpoint.name]:
        raise ValueError('Official CoVLM full checkpoint checksum changed')
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources = [Path(__file__), ROOT / 'scripts/covlm_rgb_efficiency_runtime.py',
               ROOT / 'scripts/covlm_rgb_efficiency_bootstrap_zenith.py',
               ROOT / 'scripts/custom_tasks/covlm_rgb_efficiency_zenith.sh',
               ROOT / 'scripts/evaluate_covlm_zenith.py', ROOT / 'scripts/covlm_runtime_zenith.py',
               ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='CoVLM-2.8B', modality='RGB', accepted_rgb_protocol_sha256=sha256(SAVED_RGB / 'protocol.json'),
        accepted_inference_protocol=accepted, environment=packages, native_body_parity=parity,
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        diagnostic_only=diagnostic, requested_test_size=count, formal_test_size=REQUESTS,
        warmup_requests=WARMUP, batch_size=1, concurrency=1, repetitions=1,
        warmup_policy='first20 train requests whose image filenames are absent from all FLIR/test',
        execution='load once; warm up once; save timing/VRAM; same model profiles fixed index0; no reload or second warmup',
        timing='original decoded RGB PIL and expression through native resize/processor/detector/NMS/all candidate language losses/selection; synchronized CUDA; disk decoding/IoU/serialization excluded',
        native_vision_cache='unchanged original behavior; no new inter-request feature cache',
        nvml_target_interval_ms=10, nvml_process_enforcement=False, gmac_workload=PROFILE_POLICY,
        gmac_policy='single-sample PARTIAL supported matrix/convolution ops; 1GMAC=1e9MAC; 1MAC=2FLOPs; not a test-set mean'))
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        started = time.perf_counter()
        runtime = Runtime(MODEL, 'cuda:0', ROOT)
        torch.cuda.synchronize()
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=time.perf_counter()-started, loading=runtime.loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        comparisons = []
        for identity, path in (warmup[0], test[0]):
            comparison = image_tensor_parity(runtime, path, read_image(path))
            comparisons.append(dict(identity, **comparison))
        atomic_json(output / 'input_parity.json', dict(
            **parity, native_processor_tensors_equal=True, comparisons=comparisons))

        stage = 'warmup'
        sampler.set_phase(stage)
        started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(warmup, 1):
                result = runtime(read_image(path), identity['caption'])
                torch.cuda.synchronize()
                append_row(stream, dict(identity, **result))
                show(stage, done, WARMUP, started)

        stage = 'measured'
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler.set_phase(stage)
        measured = []
        started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:count], 1):
                image = read_image(path)
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                result = runtime(image, identity['caption'])
                torch.cuda.synchronize()
                seconds = (time.perf_counter_ns()-begin) / 1e9
                iou = baseline.box_iou_float32(result['pred_xyxy'], identity['gt_xyxy']) if result['pred_xyxy'] else 0.
                row = dict(identity, **result, width=image.width, height=image.height,
                           request_seconds=seconds, iou=iou)
                append_row(stream, row)
                measured.append(row)
                show(stage, done, count, started)
        wall_seconds = time.perf_counter()-started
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
        compared = ('prompt', 'rerank_prompt', 'processed_expression', 'candidate_boxes',
                    'candidate_scores', 'response', 'pred_xyxy')
        summary.update(**execution, complete_formal_result=not diagnostic and not memory['sampling_errors'],
                       stage_wall_seconds=wall_seconds, pytorch_peak_memory=peaks, nvml=memory,
                       historical_rgb_differences={key: [i for i, (row, old) in enumerate(zip(measured, history))
                                                   if row.get(key) != old.get(key)] for key in compared})
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Saved timing/VRAM before GMACs: {output / "measure_summary.json"}', flush=True)

        stage = 'profile'
        profiled = []
        started = time.perf_counter()
        with (output / 'profile_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:PROFILE_REQUESTS], 1):
                validate_profile_sample(identity)
                image = read_image(path)
                result = profile_request(runtime, image, identity['caption'])
                row = dict(identity, **result, width=image.width, height=image.height,
                           input_shapes=dict(native_vision=result['encoder_input_shape']))
                append_row(stream, row)
                profiled.append(row)
                show(stage, done, PROFILE_REQUESTS, started)
        compute = single_sample_summary(profiled)
        compute.update(**execution, complete_formal_result=not diagnostic and compute['complete_workload'],
                       stage_wall_seconds=time.perf_counter()-started,
                       prediction_differences_from_measure=[i for i, (row, old) in enumerate(zip(profiled, measured))
                           if any(row.get(key) != old.get(key) for key in compared)])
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
