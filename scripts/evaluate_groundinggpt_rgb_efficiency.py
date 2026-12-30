#!/usr/bin/env python3
"""One-load efficiency session for the retained, corrected GroundingGPT RGB run."""
import argparse
from collections import Counter
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
import rec_evaluation as baseline
from groundinggpt_rgb_efficiency_runtime import Runtime, assert_native_parity
from rec_prompts_and_boxes import SPECS, GROUNDINGGPT_AUTHOR_TASK, task_prompt, groundinggpt_boxes
from verify_mllm_zero_shot import box_iou_float32
sha256 = baseline.sha
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_compat import verify_evaluator
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

SAVED_RGB = ROOT / 'runs/custom_official_rgb/groundinggpt/full'
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
PINNED_PACKAGES = {'torch': '2.3.1+cu121', 'transformers': '4.34.0', 'Pillow': '12.0.0'}
MODEL = ROOT / 'checkpoints/groundinggpt-7b'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def environment():
    import transformers
    versions = {name: importlib.metadata.version(name) for name in PINNED_PACKAGES}
    if versions != PINNED_PACKAGES or torch.__version__ != PINNED_PACKAGES['torch'] or transformers.__version__ != PINNED_PACKAGES['transformers']:
        raise ValueError(f'Accepted GroundingGPT dependencies changed: {versions}; imported Torch={torch.__version__}')
    expected = ROOT / '.venvs/groundinggpt_t_zenith/bin/python'
    if Path(sys.executable).absolute() != expected or sys.flags.no_site:
        raise ValueError(f'Use the original dedicated interpreter with normal startup: {expected}')
    return dict(packages=versions, python=sys.version, executable=sys.executable,
                torch_file=torch.__file__, transformers_file=transformers.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                torch_threads=torch.get_num_threads(), sys_path=sys.path,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark)


def plan():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    if (accepted['model_key'] != 'groundinggpt' or accepted['modality'] != 'RGB'
            or accepted['limit'] is not None or accepted['expression_policy'] != 'verbatim'
            or accepted['task_template'] != GROUNDINGGPT_AUTHOR_TASK or accepted['spec'] != SPECS['groundinggpt']
            or accepted['single_box_policy'] != 'exactly one valid FINAL box; otherwise miss; no union/no GT selection'):
        raise ValueError('Accepted corrected GroundingGPT RGB protocol differs')
    verify_evaluator('groundinggpt', accepted['source_sha256'], baseline.source_files('groundinggpt'), prefix='scripts')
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
                sample_seed=baseline.seed_for('groundinggpt', DATASET, split, index, str(record[3])))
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
        if row['query'] != task_prompt(identity['caption'], 'groundinggpt'):
            raise ValueError(f'Original RGB prompt differs: {identity["index"]}')
        decoded = groundinggpt_boxes(row['author_postprocessed_response'], *row['original_size'])
        if any(decoded[k] != row[k] for k in decoded):
            raise ValueError(f'Accepted corrected parser differs: {identity["index"]}')
    validate_profile_sample(test[0][0])
    return accepted, warmup, test, history


def read_image(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def infer(runtime, image, path, identity):
    # The unchanged runtime sets both native Torch RNGs from this original sample seed.
    return runtime(image, path, identity['caption'], identity['sample_seed'])


def iou(pred, gt):
    return float(box_iou_float32(pred, gt)) if pred is not None else 0.


def parameters(model):
    # Native CLIP lives in a Python list, so model.parameters() alone omits it.
    unique = {id(value): value for value in model.parameters()}
    registered = sum(value.numel() for value in unique.values())
    vision = model.get_model().vision_tower[0]
    for value in vision.parameters():
        unique[id(value)] = value
    dtypes = Counter()
    for value in unique.values():
        dtypes[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtypes), registered_model_parameters=registered,
                additional_unregistered_clip_parameters=total-registered,
                scope='whole native loaded model plus unregistered CLIP; unused audio/video branches are included in stored parameters, not claimed as active RGB parameters')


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
    print(f'Preflight: GroundingGPT RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'native square-pad CLIP336; BF16 model/FP16 pixels; sampled temp0.2 max512; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for formal efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'groundinggpt').resolve()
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
    sources = [Path(__file__), ROOT/'scripts/custom_tasks/groundinggpt_rgb_efficiency_zenith.sh',
        ROOT/'scripts/groundinggpt_rgb_efficiency_bootstrap.py', ROOT/'scripts/groundinggpt_rgb_efficiency_runtime.py',
        ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
        ROOT/'scripts/rgb_efficiency_support.py', ROOT/'scripts/rgb_efficiency_single_sample.py',
        ROOT/'vendor/GroundingGPT/lego/mm_utils.py', ROOT/'vendor/GroundingGPT/lego/LEGO.py',
        ROOT/'vendor/GroundingGPT/lego/model/builder.py',
        *(ROOT/'scripts'/name for name in baseline.source_files('groundinggpt'))]
    atomic_json(output / 'protocol.json', dict(
        method='GroundingGPT-7B', modality='RGB', accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB/'protocol.json'), accepted_inference_protocol=accepted,
        environment=packages, source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        native_runtime='groundinggpt_runtime.GroundingGPTRuntime; original constructor/body; disk image delivery outside timer',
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
        runtime = Runtime(MODEL, 'cuda:0')
        saved_loading = json.loads((SAVED_RGB/'loading_info.json').read_text())
        if runtime.loading != saved_loading: raise ValueError('Accepted GroundingGPT model/processor/loading changed')
        torch.cuda.synchronize()
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=time.perf_counter()-start, loading=runtime.loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))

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
                                                   for key in ('query', 'rendered_chat_prompt', 'response', 'author_postprocessed_response', 'pred_xyxy')})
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
                           if any(row.get(key) != old.get(key) for key in ('query', 'rendered_chat_prompt', 'response', 'author_postprocessed_response', 'pred_xyxy'))])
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
