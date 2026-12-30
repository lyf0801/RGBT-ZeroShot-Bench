#!/usr/bin/env python3
"""One-process LocateAnything-3B RGB efficiency run on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import torch

from datasets.rgbt_grounding import split_path
from evaluate_locateanything import (
    GENERATION, PROMPT, REVISION, AUTHOR_README_SHA256, Runtime, seed_for,
    select_box, sha as locate_sha,
)
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
CHECKPOINT = ROOT / 'checkpoints/locateanything-3b'
HISTORY = ROOT / 'runs/custom_official_rgb/locateanything/full'
ACCEPTED = ROOT / 'configs/efficiency/locateanything.json'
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


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL row: {path}')
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'Expected JSON objects in {path}')
    return rows


def gt_box(record):
    x, y, width, height = map(float, record[2])
    return [x, y, x + width, y + height]


def resolve_rgb(filename):
    path = IMAGE_ROOT / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        for prefix in ('../../', '../../'):
            if target.startswith(prefix):
                relocated = ROOT.parents[1] / target[len(prefix):]
                if relocated.is_file():
                    return relocated
    raise FileNotFoundError(path)


def environment():
    expected_python = ROOT / '.venvs/locateanything_t_zenith/bin/python'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the accepted LocateAnything Python: {expected_python}')
    packages = {name: importlib.metadata.version(name)
                for name in ('torch', 'transformers', 'numpy', 'Pillow')}
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    expected = accepted['environment']
    actual = dict(packages, torch=torch.__version__)
    if actual != expected:
        raise ValueError(f'LocateAnything environment differs from accepted RGB: expected {expected}, got {actual}')
    return dict(packages=actual, executable=sys.executable, python=sys.version,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(HISTORY, ACCEPTED, exact=True)
    if accepted.get('model') != 'nvidia/LocateAnything-3B' or accepted.get('revision') != REVISION:
        raise ValueError('Accepted LocateAnything checkpoint identity differs')
    if accepted.get('prompt') != PROMPT or accepted.get('generation') != GENERATION:
        raise ValueError('LocateAnything prompt or generation settings differ from accepted RGB')
    if accepted.get('seed') != 2026:
        raise ValueError(f'Unexpected accepted LocateAnything seed: {accepted.get("seed")}')
    if accepted.get('precision') != 'BF16 CUDA / FP32 CPU; author worker default':
        raise ValueError('Accepted LocateAnything precision differs')
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity.get('revision') != REVISION or integrity.get('repo') != 'nvidia/LocateAnything-3B':
        raise ValueError('LocateAnything checkpoint integrity identity differs')
    if integrity.get('sha256') != accepted['weight_sha256']:
        raise ValueError('LocateAnything checkpoint hash manifest differs from accepted RGB')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'LocateAnything checkpoint SHA256 mismatch: {path}')
    if sha256(CHECKPOINT / 'README.md') != AUTHOR_README_SHA256:
        raise ValueError('Pinned LocateAnything author worker README changed')

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        key = f'{DATASET}/{split}'
        if accepted['annotations'][key]['sha256'] != digest:
            raise ValueError(f'FLIR/{split} annotation hash differs from accepted RGB')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty LocateAnything expression at FLIR record {index}')
        resolve_rgb(record[0])

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted LocateAnything RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        expected_seed = seed_for(DATASET, 'test', index, str(record[0]), str(record[3]), accepted['seed'])
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3])
                or row.get('gt_xyxy') != gt_box(record)
                or row.get('task_prompt') != PROMPT.format(expression=str(record[3]))
                or row.get('sample_seed') != expected_seed):
            raise ValueError(f'Accepted LocateAnything RGB history identity/protocol mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), hashes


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


def request(runtime, record, index, device, timed=False, profile=False, split='test'):
    image_path = resolve_rgb(record[0])
    gt = gt_box(record)
    seed = seed_for(DATASET, split, index, str(record[0]), str(record[3]), 2026)
    started = time.perf_counter_ns() if timed else None
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(image_path, str(record[3]), 'rgb', seed)
            torch.cuda.synchronize(device)
        result.update(count_profile_ops(trace))
    else:
        result = runtime(image_path, str(record[3]), 'rgb', seed)
        torch.cuda.synchronize(device)
    pred = result.get('pred_xyxy')
    result.update(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
                  gt_xyxy=gt, iou=float(box_iou_float32(pred, gt)) if pred else 0.0,
                  invalid=pred is None)
    if timed:
        result['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test, hashes = load_plan()
    print(f'Preflight: LocateAnything RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native original-size/hybrid sampled2048/BF16; first-box parser; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')
    if args.smoke_only:
        runtime = Runtime(CHECKPOINT, 'cuda:0')
        row = request(runtime, test[0][1], 0, torch.device('cuda:0'))
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; pred_valid={not row['invalid']}; "
              f"candidate_count={len(row.get('candidate_boxes') or [])}; box={row['pred_xyxy']}; "
              f"sample_seed={row['sample_seed']}", flush=True)
        return

    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/locateanything').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/locateanything_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/evaluate_locateanything.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='LocateAnything-3B (pinned author ground_single; first-box benchmark adaptation)',
        modality='RGB', accepted_rgb_root=str(HISTORY),
        accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        environment=packages,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one native Runtime load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; '
                  'reuse same Runtime for fixed test index0 GMACs; no reload or extra warmup',
        measurement_boundary='full native ground_single call including original-size PIL image input, '
                             'official processor, hybrid sampled generation, author parser and first-box selection; '
                             'CUDA synchronized; IoU and writes outside',
        prompt=PROMPT, generation=GENERATION, seed=accepted['seed'],
        seed_identity=accepted['seed_identity'], precision=accepted['precision'],
        preprocessing=accepted['preprocessing'], selection=accepted['selection'],
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, accepted_model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = Runtime(CHECKPOINT, 'cuda:0')
        torch.cuda.synchronize()
        model = runtime.worker.model
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='all LocateAnything-3B model parameters',
                            model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - load_started,
                            strict_shape_audit=runtime.loading)
        atomic_json(output / 'runtime.json', runtime_info)
        device = torch.device('cuda:0')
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
                          f'Acc50={100*sum(item["iou"]>=.5 for item in measured)/done:.2f} '
                          f'Acc70={100*sum(item["iou"]>=.7 for item in measured)/done:.2f} '
                          f'invalid={invalid} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(row, allow_nan=False) + '\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**runtime_info, wall_seconds=wall,
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                reserved_bytes=torch.cuda.max_memory_reserved(device)),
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
                                                for key in ('pred_xyxy', 'raw_answer', 'sample_seed')})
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
