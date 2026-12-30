#!/usr/bin/env python3
"""One-process RGB efficiency measurement for the accepted IoU-PD REC path."""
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
from ioupd_integrity_zenith import REPO, REVISION, verify
from ioupd_runtime_zenith import PROMPT, Runtime
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASET = 'rgbtvg_flir'
IMAGE_ROOT = DATA / 'image_data'
MODEL = ROOT / 'checkpoints/iou-pd'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete retained prediction row: {path}')
    return [json.loads(line) for line in raw.splitlines()]


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def environment():
    expected_python = ROOT.parent.parent / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the accepted IoU-PD RGB interpreter: {expected_python}')
    expected = {'torch': '2.8.0', 'torchvision': '0.23.0', 'transformers': '4.57.1',
                'accelerate': '1.10.1', 'safetensors': '0.8.0', 'Pillow': '12.3.0'}
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected:
        raise ValueError(f'Accepted IoU-PD RGB environment differs: expected {expected}, got {actual}')
    import transformers
    return dict(packages=actual, executable=sys.executable, python=sys.version,
                torch=torch.__version__, torch_file=torch.__file__,
                transformers_file=transformers.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    accepted = json.loads((ROOT / 'configs/efficiency/ioupd.json').read_text())
    integrity = verify(MODEL, ROOT)
    if accepted.get('runtime_sha256') != sha256(ROOT / 'scripts/ioupd_runtime_zenith.py'):
        raise ValueError('Accepted IoU-PD RGB runtime source differs')
    if accepted.get('evaluator_sha256') != sha256(ROOT / 'scripts/evaluate_ioupd_zenith.py'):
        raise ValueError('Accepted IoU-PD RGB evaluator source differs')
    required = dict(model=REPO, model_revision=REVISION, integrity=integrity,
        modality='RGB only; no teacher, GT box overlay, location hint or thermal input',
        preprocessing='original RGB -> checkpoint AutoProcessor unchanged; no external resize/padding',
        prompt=PROMPT,
        decoding=dict(dtype='auto (checkpoint BF16)', do_sample=False, max_new_tokens=128, use_cache=True),
        selection='first explicit 4-coordinate tuple; fixed 0..1000 scale; corners canonicalized and clipped per Appendix B.2; no GT selection',
        parser_boundary='Author full fallback parser unavailable: explicit tuple grammar and first-box policy are benchmark interface decisions',
        versions={name: importlib.metadata.version(name) for name in
                  ('torch', 'torchvision', 'transformers', 'accelerate', 'safetensors', 'Pillow')},
        limit=None, seed=2026, metric='continuous xyxy IoU in float32; thresholds >=0.5 and >=0.7')
    for key, value in required.items():
        if accepted.get(key) != value:
            raise ValueError(f'Accepted IoU-PD RGB protocol differs: {key}')

    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    if sha256(train_path) != accepted['annotations'][f'{DATASET}/train'] or sha256(test_path) != accepted['annotations'][f'{DATASET}/test']:
        raise ValueError('FLIR train/test annotations changed since accepted RGB run')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, got {len(test)}')
    test_images = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train) if str(row[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmup requests')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]), caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test))


def image_path(filename):
    path = IMAGE_ROOT / 'rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        old = os.readlink(path)
        prefix = '../../'
        if old.startswith(prefix):
            zenith_home = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1])))
            relocated = zenith_home / old[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def count_profile_ops(trace):
    counted, other, omitted = Counter(), Counter(), Counter()
    for event in trace.key_averages():
        flops = int(event.flops or 0)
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


def measure_one(runtime, record, index, device, split='test', profile=False):
    path = image_path(record[0])
    gt = gt_box(record)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(path, str(record[3]))
            torch.cuda.synchronize(device)
        result.update(count_profile_ops(trace))
    else:
        result = runtime(path, str(record[3]))
    result.update(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
                  gt_xyxy=gt, iou=float(box_iou_float32(result['pred_xyxy'], gt)) if result['pred_xyxy'] else 0.0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test = load_plan()
    print(f'Preflight: IoU-PD RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; checkpoint AutoProcessor/dtype=auto/greedy128; fixed GMAC sample=test index0', flush=True)
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/ioupd').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/ioupd_rgb_efficiency.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_ioupd_zenith.py', ROOT / 'scripts/ioupd_runtime_zenith.py',
                    ROOT / 'scripts/ioupd_integrity_zenith.py']
    atomic_json(output / 'protocol.json', dict(
        method='IoU-PD-4B', modality='RGB', accepted_rgb_root=None,
        accepted_rgb_protocol_sha256=None,
        accepted_rgb_evaluator_sha256=accepted['evaluator_sha256'],
        environment=packages, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one model/processor load; 20 image-disjoint train warmups; full FLIR/test timing; same loaded model fixed test index0 profile; no reload or additional warmup',
        measurement_boundary='full native Runtime request including PIL decode, checkpoint AutoProcessor, H2D, generate and response parse; CUDA synchronized; IoU and writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operators only; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = Runtime(MODEL, 'cuda:0', ROOT)
        model = runtime.model
        torch.cuda.synchronize()
        unique = {id(parameter): parameter for parameter in model.parameters()}
        parameter_count = sum(parameter.numel() for parameter in unique.values())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), processor_instance_id=id(runtime.processor),
            model_load_count=1, parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
            parameter_scope='all IoU-PD parameters; shared Parameter objects counted once',
            model_class=type(model).__name__, model_dtype=str(model.dtype), attention=model.config._attn_implementation,
            quantization=False, cpu_offload=False, checkpoint_loading=runtime.loading)
        atomic_json(output / 'runtime.json', dict(**runtime_info, loading_seconds=time.perf_counter() - load_started,
                    gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        device = torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'; sampler.set_phase(stage); warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (train_index, record) in enumerate(warmup, 1):
                row = measure_one(runtime, record, train_index, device, split='train')
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == WARMUP:
                    print(f'warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'; sampler.set_phase(stage); measured = []; measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (index, record) in enumerate(test, 1):
                torch.cuda.synchronize(device); begin = time.perf_counter_ns()
                row = measure_one(runtime, record, index, device)
                torch.cuda.synchronize(device); row['request_seconds'] = (time.perf_counter_ns() - begin) / 1e9
                measured.append(row); stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == REQUESTS:
                    invalid = sum(item['pred_xyxy'] is None for item in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} Acc50={100*sum(item["iou"] >= .5 for item in measured)/done:.2f} Acc70={100*sum(item["iou"] >= .7 for item in measured)/done:.2f} invalid={invalid} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished'); sampler.stop(); nvml = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(device), reserved_bytes=torch.cuda.max_memory_reserved(device))
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
            stream.writelines(json.dumps(row) + '\n' for row in sampler.samples); stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**runtime_info, wall_seconds=wall, pytorch_peak_memory=peaks, nvml=nvml,
                       complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'; index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        profile = measure_one(runtime, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('query', 'response', 'pred_xyxy')})
        profile_for_summary = dict(profile)
        profile_for_summary.setdefault('status', 'no_supported_mac_estimate')
        computed = single_sample_summary([profile_for_summary])
        computed.update(profile); atomic_json(output / 'profile_summary.json', computed)
        print(f'Fixed-sample GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error), traceback=traceback.format_exc(), complete_formal_result=False)); raise
    finally:
        if not sampler_closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__':
    main()
