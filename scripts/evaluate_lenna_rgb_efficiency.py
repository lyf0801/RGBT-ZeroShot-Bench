#!/usr/bin/env python3
"""One-process Lenna-7B RGB efficiency measurement on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'vendor/Lenna_zenith'),
                str(ROOT / '.venvs/lenna_zenith/runtime'), str(ROOT)]

import torch

from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
CHECKPOINT = ROOT / 'checkpoints/lenna-7b'
HISTORY = ROOT / 'runs/custom_official_rgb/lenna/full'
ACCEPTED = ROOT / 'configs/efficiency/lenna.json'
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
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def resolve_rgb(filename):
    path = IMAGE_ROOT / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        old_prefix = '../../'
        if target.startswith(old_prefix):
            relocated = ROOT.parents[1] / target[len(old_prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def environment():
    expected_python = ROOT.parents[1] / 'miniconda3/envs/pytorch2.3.1/bin/python3.10'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the accepted Lenna RGB interpreter: {expected_python}')
    expected = {
        'torch': '1.13.1+cu117', 'transformers': '4.31.0', 'mmcv': '2.1.0',
        'mmdet': '3.2.0', 'mmengine': '0.10.5',
    }
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected:
        raise ValueError(f'Accepted Lenna RGB environment differs: expected {expected}, got {actual}')
    return dict(packages=actual, executable=sys.executable, python=sys.version,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def validate_checkpoint(accepted):
    from rgb_efficiency_compat import lenna_bert_matches
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text())
    if integrity != accepted['checkpoint_integrity']:
        raise ValueError('Lenna checkpoint integrity manifest differs from accepted RGB protocol')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Lenna checkpoint checksum mismatch: {path}')
    auxiliary = accepted['auxiliary_checkpoints']
    for key, directory in [('clip', ROOT / 'checkpoints/clip-vit-large-patch14'),
                            ('bert', ROOT / 'checkpoints/bert-base-uncased')]:
        manifest_path = directory / 'integrity_verified.json'
        if key == 'bert':
            manifest_path = directory / 'download_provenance.json'
        manifest = json.loads(manifest_path.read_text())
        expected = auxiliary[key]
        if key == 'bert':
            if not lenna_bert_matches(manifest, expected):
                raise ValueError('Lenna BERT receipt differs from the pinned RGB assets')
            digests = {name: item['sha256'] for name, item in expected['files'].items()}
        elif manifest == expected:
            digests = expected['sha256']
        else:
            raise ValueError(f'Lenna {key} auxiliary checkpoint differs from accepted RGB protocol')
        for name, digest in digests.items():
            if sha256(directory / name) != digest:
                raise ValueError(f'Lenna {key} file mismatch: {name}')
    return integrity


def load_plan():
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(HISTORY, ACCEPTED, exact=True)
    if accepted.get('model') != 'mtgv/Lenna-7B' or accepted.get('revision') != '94be18f4f00d07877e615bcd9a932ca8189f4f76':
        raise ValueError('Unexpected accepted Lenna checkpoint identity')
    if accepted.get('input_modality') != 'RGB' or accepted.get('precision') != 'FP32 per official chat.py; no quantization/autocast':
        raise ValueError('Accepted Lenna protocol is not the original FP32 RGB path')
    if accepted.get('runtime_versions') != environment()['packages']:
        raise ValueError('Accepted Lenna runtime versions differ')
    if accepted.get('evaluator_sha256') != sha256(ROOT / 'scripts/evaluate_lenna_zenith.py'):
        raise ValueError('Accepted Lenna RGB evaluator source differs')
    if accepted.get('runtime_sha256') != sha256(ROOT / 'scripts/lenna_runtime_zenith.py'):
        raise ValueError('Accepted Lenna RGB runtime source differs')
    for relative, digest in accepted['official_source_sha256'].items():
        path = ROOT / 'vendor/Lenna_zenith' / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Lenna official source differs: {path}')
    validate_checkpoint(accepted)

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    annotation_hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in annotation_hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'Accepted Lenna {split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, got {len(test)}')
    test_images = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train)
              if str(row[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty expression at FLIR record {index}')
        resolve_rgb(record[0])

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted Lenna RGB history incomplete: {len(history)}')
    for index, (record, row) in enumerate(zip(test, history)):
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt_box(record)):
            raise ValueError(f'Accepted Lenna RGB identity mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), annotation_hashes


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


def measure_one(runtime, record, index, device, timed=False, profile=False):
    path = resolve_rgb(record[0])
    started = time.perf_counter_ns() if timed else None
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
    torch.cuda.synchronize(device)
    gt = gt_box(record)
    pred = result.get('pred_xyxy')
    result.update(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
                  gt_xyxy=gt, iou=float(box_iou_float32(pred, gt)) if pred else 0.0,
                  invalid=pred is None)
    if timed:
        result['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test, hashes = load_plan()
    print(f'Preflight: Lenna-7B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; FP32/native CLIP224+MMDet keep-ratio 800/1333; greedy512; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/lenna').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/lenna_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/lenna_runtime_zenith.py', ROOT / 'scripts/evaluate_lenna_zenith.py',
                    ROOT / 'scripts/rexseek_resume.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='Lenna-7B', modality='RGB', accepted_rgb_root=str(HISTORY),
        accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED), environment=packages,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one official Runtime load; 20 image-disjoint train warmups; full FLIR/test timing; same Runtime fixed test index0 GMAC profile; no reload or extra warmup',
        measurement_boundary='complete native Runtime call including RGB read, CLIP and MMDet preprocessing, tokenizer, native detector/LLM inference and top-score selection; CUDA synchronized; IoU and writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operators only; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        started = time.perf_counter()
        from lenna_runtime_zenith import Runtime
        runtime = Runtime(CHECKPOINT, 'cuda:0', ROOT)
        torch.cuda.synchronize()
        unique = {id(parameter): parameter for parameter in runtime.model.parameters()}
        params = sum(parameter.numel() for parameter in unique.values())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.model),
                            tokenizer_instance_id=id(runtime.tokenizer), model_load_count=1,
                            parameter_count=params, parameter_count_b=params / 1e9,
                            parameter_scope='all unique Lenna model parameters, including visual/detector modules',
                            model_class=type(runtime.model).__name__, model_dtype=str(next(runtime.model.parameters()).dtype),
                            loading=runtime.loading, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - started)
        atomic_json(output / 'runtime.json', runtime_info)
        device = torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (train_index, record) in enumerate(warmup, 1):
                row = measure_one(runtime, record, train_index, device)
                row['split'] = 'train'
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % WARMUP == 0 or done == WARMUP:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'
        sampler.set_phase(stage)
        measured = []
        measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(test, 1):
                row = measure_one(runtime, record, index, device, timed=True)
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
        memory = dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                      reserved_bytes=torch.cuda.max_memory_reserved(device))
        summary = timing_summary(measured)
        summary.update(**runtime_info, wall_seconds=wall, pytorch_peak_memory=memory,
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        profile = measure_one(runtime, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('pred_xyxy', 'prompt', 'response')})
        profile_for_summary = dict(profile)
        profile_for_summary.setdefault('status', 'no_supported_mac_estimate')
        computed = single_sample_summary([profile_for_summary])
        computed.update(profile)
        atomic_json(output / 'profile_summary.json', computed)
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
