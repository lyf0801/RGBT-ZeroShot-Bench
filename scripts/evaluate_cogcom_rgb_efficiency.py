#!/usr/bin/env python3
"""One-load CogCoM RGB efficiency session using the accepted RGB inference."""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch
from PIL import Image

import evaluate_cogcom_zenith as baseline
from cogcom_rgb_efficiency_runtime import Runtime, assert_native_parity, image_tensor_parity
from cogcom_runtime_zenith import PROMPT, parse_boxes
from cogcom_data_zenith import split_path
from rexseek_resume import append_row, read_rows
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/cogcom-grounding-17b'
SAVED_RGB = ROOT / 'runs/custom_official_rgb/cogcom/full'
DATASET = 'rgbtvg_flir'
WARMUP = 20
REQUESTS = 2104
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def environment():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    saved = json.loads((ROOT / '.venvs/cogcom_zenith/environment.json').read_text())
    pinned = dict(saved['base_packages'], **saved['private_packages'])
    actual = {name: importlib.metadata.version(name) for name in pinned}
    if actual != pinned:
        raise ValueError(f'CogCoM RGB package versions changed: {[(n,pinned[n],actual[n]) for n in pinned if pinned[n]!=actual[n]]}')
    for name, version in accepted['versions'].items():
        if actual[name] != version:
            raise ValueError(f'Accepted RGB version mismatch: {name}')
    import transformers
    if torch.__version__ != actual['torch'] or transformers.__version__ != actual['transformers']:
        raise ValueError('Imported Torch/Transformers disagree with accepted metadata')
    return dict(packages=actual, python=sys.version, executable=sys.executable,
                torch_file=torch.__file__, transformers_file=transformers.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                torch_threads=torch.get_num_threads(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark)


def rgb_path(image_root, filename):
    """Same read-only old-prefix relocation as cogcom_worker_zenith.sh."""
    path = image_root / filename
    if path.is_symlink():
        target = os.readlink(path)
        old_prefix = '../../'
        if target.startswith(old_prefix):
            relocated = ROOT.parents[1] / target[len(old_prefix):]
            if relocated.is_file():
                return relocated
    return path


def plan():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    expected_sources = {
        'evaluator_sha256': ROOT / 'scripts/evaluate_cogcom_zenith.py',
        'runtime_sha256': ROOT / 'scripts/cogcom_runtime_zenith.py',
    }
    for field, path in expected_sources.items():
        if sha256(path) != accepted[field]:
            raise ValueError(f'Accepted CogCoM RGB source changed: {path}')
    expected_decoding = dict(dtype="BF16, official SAT --bf16", max_length=2048,
        top_p=0.4, top_k=1, temperature=0.8, repetition_penalty=1.2,
        add_preprompt=False, no_prompt=False, english=True, parse_result=False)
    if (not accepted['modality'].startswith('RGB only') or accepted['limit'] is not None
            or accepted['seed'] != 2026 or accepted['prompt'] != PROMPT
            or accepted['decoding'] != expected_decoding):
        raise ValueError('Unexpected accepted CogCoM RGB inference settings')
    parity = assert_native_parity()
    integrity = baseline.verify(MODEL, ROOT)
    if integrity != accepted['integrity']:
        raise ValueError('CogCoM model/tokenizer provenance differs from accepted RGB')
    records = {}
    for split in ('train', 'test'):
        path = split_path(DATA / 'ref_data_shuffled', DATASET, split)
        if sha256(path) != accepted['annotations'][f'{DATASET}/{split}']:
            raise ValueError(f'FLIR/{split} annotations changed')
        records[split] = torch.load(path, map_location='cpu', weights_only=False)
    if len(records['test']) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test requests')
    test_names = {str(row[0]) for row in records['test']}
    warmup = [(i, row) for i, row in enumerate(records['train'])
              if str(row[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 non-test-image training requests')
    image_root = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'

    def prepare(split, selected):
        result = []
        for index, record in selected:
            path = rgb_path(image_root, record[0])
            if not path.is_file() or not str(record[3]).strip():
                raise ValueError(f'Missing RGB image or expression at {split}:{index}: {path}')
            identity = dict(index=index, split=split, filename=record[0], caption=str(record[3]),
                            gt_xyxy=baseline.gt_box(record))
            result.append((identity, path))
        return result

    warmup = prepare('train', warmup)
    test = prepare('test', enumerate(records['test']))
    history = read_rows(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError('Accepted RGB test predictions are incomplete')
    for (identity, path), row in zip(test, history):
        if any(identity[key] != row.get(key) for key in ('index', 'filename', 'caption', 'gt_xyxy')):
            raise ValueError(f'Historical RGB identity mismatch at {identity["index"]}')
        if row['prompt'] != PROMPT.format(phrase=identity['caption']):
            raise ValueError(f'Historical RGB query mismatch at {identity["index"]}')
        decoded = parse_boxes(row['response'], row['width'], row['height'])
        if any(decoded[key] != row[key] for key in decoded):
            raise ValueError(f'Historical RGB decoding mismatch at {identity["index"]}')
    return accepted, parity, warmup, test, history


def read_image(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def parameters(model):
    unique = {id(parameter): parameter for parameter in model.parameters()}
    dtype_counts = Counter()
    for parameter in unique.values():
        dtype_counts[str(parameter.dtype)] += parameter.numel()
    total = sum(parameter.numel() for parameter in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtype_counts),
                scope='entire native CogCoM SAT model: EVA vision encoder, GLU projector and language model')


def show_progress(stage, done, planned, started):
    if done % 20 == 0 or done == planned:
        print(f'{stage}: {done}/{planned} elapsed={time.perf_counter()-started:.1f}s', flush=True)


def profile_request(runtime, image, caption, path):
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            with_flops=True, record_shapes=False, profile_memory=False) as profiler:
        result = runtime(image, caption, path)
        torch.cuda.synchronize()
    counted = Counter()
    omitted = Counter()
    for event in profiler.key_averages():
        if event.flops and event.key in MAC_OPERATORS:
            counted[event.key] += int(event.flops)
        elif not event.flops:
            omitted[event.key] += int(event.count)
    flops = sum(counted.values())
    return dict(result, status='partial' if flops else 'no_supported_mac_estimate',
                gmacs=flops/2e9 if flops else None, gflops=flops/1e9 if flops else None,
                profiler_flops_by_operator=dict(counted),
                profiler_ops_without_flop_estimate=dict(omitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan-only', action='store_true')
    modes.add_argument('--diagnostic-limit', type=int, choices=range(1,21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    packages = environment()
    accepted, parity, warmup, test, history = plan()
    print(f'Preflight: CogCoM RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'BF16 official SAT native490; same-process timing then GMACs; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'cogcom').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh efficiency run directory below {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources = [Path(__file__), ROOT / 'scripts/cogcom_rgb_efficiency_runtime.py',
               ROOT / 'scripts/cogcom_rgb_efficiency_bootstrap_zenith.py',
               ROOT / 'scripts/custom_tasks/cogcom_rgb_efficiency_zenith.sh',
               ROOT / 'scripts/cogcom_runtime_zenith.py',
               ROOT / 'scripts/evaluate_cogcom_zenith.py',
               ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='CogCoM-grounding-17B', modality='RGB',
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB / 'protocol.json'),
        accepted_inference_protocol=accepted, environment=packages,
        source_sha256={str(path.relative_to(ROOT)):sha256(path) for path in sources},
        diagnostic_only=diagnostic, requested_test_size=count, formal_test_size=REQUESTS,
        warmup_requests=WARMUP, repetitions=1, batch_size=1, concurrency=1,
        warmup_policy='first20 FLIR/train requests with image names absent from all FLIR/test images',
        execution='one model load; warmup once; time/save full test; profile fixed FLIR/test index0 in same process/model without rewarming',
        timing='decoded original RGB PIL plus original source path and verbatim expression to decoded answer/parsed box; synchronized CUDA; image decoding, IoU and serialization excluded',
        nvml_target_interval_ms=10, nvml_process_enforcement=False,
        gmac_workload=PROFILE_POLICY,
        gmac_policy='partial supported matrix/convolution operations; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs; do not represent omitted native attention/custom operations as full compute',
        native_inference_parity=parity))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        torch.manual_seed(accepted['seed'])
        start = time.perf_counter()
        runtime = Runtime(MODEL, 'cuda:0', ROOT)
        torch.cuda.synchronize()
        startup_seconds = time.perf_counter()-start
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime),
                         model_instance_id=id(runtime.model), model_load_count=1,
                         warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=startup_seconds, loading=runtime.loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        parity_rows = []
        for identity, path in (warmup[0], test[0]):
            shapes = image_tensor_parity(runtime, path, read_image(path), identity['caption'])
            parity_rows.append(dict(identity, tensor_shapes=shapes))
        atomic_json(output / 'input_parity.json', dict(
            **parity, tensor_comparisons=parity_rows, native_processor_tensors_equal=True))

        stage = 'warmup'
        sampler.set_phase(stage)
        start = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (identity, path) in enumerate(warmup,1):
                result = runtime(read_image(path), identity['caption'], path)
                torch.cuda.synchronize()
                append_row(stream, dict(identity, **result))
                show_progress(stage,done,WARMUP,start)

        measured = []
        stage = 'measured'
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler.set_phase(stage)
        start = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done,(identity,path) in enumerate(test[:count],1):
                image = read_image(path)
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                result = runtime(image,identity['caption'],path)
                torch.cuda.synchronize()
                seconds = (time.perf_counter_ns()-begin)/1e9
                box = result['pred_xyxy']
                iou = box_iou_float32(box,identity['gt_xyxy']) if box is not None else 0.
                row = dict(identity,**result,width=image.width,height=image.height,
                           request_seconds=seconds,iou=iou)
                append_row(stream,row)
                measured.append(row)
                show_progress(stage,done,count,start)
        measured_wall = time.perf_counter()-start
        sampler.set_phase('measure_finished')
        sampler.stop()
        memory = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                     reserved_bytes=torch.cuda.max_memory_reserved())
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(row)+'\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        timing = timing_summary(measured)
        timing.update(**execution,complete_formal_result=not diagnostic and not memory['sampling_errors'],
                      stage_wall_seconds=measured_wall,pytorch_peak_memory=peaks,nvml=memory,
                      historical_rgb_differences={
                          key:[i for i,(row,previous) in enumerate(zip(measured,history))
                               if row.get(key) != previous.get(key)]
                          for key in ('prompt','response','pred_xyxy')})
        atomic_json(output / 'measure_summary.json',timing)
        print(f'Saved timing/VRAM before GMACs: {output / "measure_summary.json"}',flush=True)

        stage = 'profile'
        operators = Counter()
        omitted = Counter()
        differences = []
        supported = 0
        start = time.perf_counter()
        with (output / 'profile_requests.jsonl').open('x',encoding='utf-8') as stream:
            for done,(identity,path) in enumerate(test[:PROFILE_REQUESTS],1):
                validate_profile_sample(identity)
                result = profile_request(runtime,read_image(path),identity['caption'],path)
                operators.update(result['profiler_flops_by_operator'])
                omitted.update(result['profiler_ops_without_flop_estimate'])
                supported += int(result['status']=='partial')
                if any(result.get(key)!=measured[done-1].get(key)
                       for key in ('prompt','response','pred_xyxy')):
                    differences.append(identity['index'])
                profile_row = dict(identity,**result)
                append_row(stream,profile_row)
                show_progress(stage,done,PROFILE_REQUESTS,start)
        total = sum(operators.values())
        summary = dict(
            **execution, **single_sample_summary([profile_row]),
            complete_formal_result=not diagnostic and supported==PROFILE_REQUESTS,
            profiler_flops_by_operator=dict(operators),
            profiler_ops_without_flop_estimate=dict(omitted),
            prediction_differences_from_measure=differences,
            stage_wall_seconds=time.perf_counter()-start)
        atomic_json(output / 'profile_summary.json',summary)
        print(f'Saved GMACs (partial operator coverage): {output / "profile_summary.json"}',flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json',dict(
            error=repr(error),traceback=traceback.format_exc(),complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()
        lock.close()


if __name__=='__main__':
    main()
