#!/usr/bin/env python3
"""One-process LLMDet-L author-REC efficiency measurement on FLIR/test."""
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
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / '.venvs/llmdet_rec_packages'),
                str(ROOT / '.venvs/egm/lib/python3.12/site-packages')]

import torch

from datasets.rgbt_grounding import split_path
from llmdet_rec_runtime import Runtime, OFFICIAL_COMMIT, SOURCE_SHA
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
MODEL = ROOT / 'checkpoints/llmdet_large'
ACCEPTED = ROOT / 'configs/efficiency/llmdet.json'
HISTORY = ROOT / 'runs/custom_official_rgb/llmdet_rec/full'
OFFICIAL_SOURCE = ROOT / 'vendor/LLMDet/mmdet/models/detectors/grounding_dino.py'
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


def ground_truth(record):
    x, y, width, height = map(float, record[2])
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
    expected_python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured LLMDet interpreter: {expected_python}')
    packages = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'accelerate', 'timm', 'nltk', 'safetensors', 'Pillow')}
    expected = {'torch': '2.8.0', 'transformers': '4.57.1', 'accelerate': '1.10.1',
                'timm': '1.0.16', 'nltk': '3.8.1'}
    if any(packages.get(name) != version for name, version in expected.items()):
        raise ValueError(f'Unexpected LLMDet REC environment: expected {expected}, got {packages}')
    return dict(packages=packages, executable=sys.executable, python=sys.version,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(HISTORY, ACCEPTED, exact=True)
    if accepted.get('protocol') != 'llmdet_hf_author_rec_v1' or accepted.get('precision') != 'float32':
        raise ValueError('Accepted LLMDet efficiency protocol is not the FP32 author-REC path')
    actual_commit = subprocess.check_output(
        ['git', '-C', str(ROOT / 'vendor/LLMDet'), 'rev-parse', 'HEAD'], text=True).strip()
    if (accepted.get('official_commit') != OFFICIAL_COMMIT or actual_commit != OFFICIAL_COMMIT
            or accepted.get('official_detector_source_sha256') != SOURCE_SHA
            or sha256(OFFICIAL_SOURCE) != SOURCE_SHA):
        raise ValueError('Official LLMDet REC source commit/hash differs')
    if sha256(MODEL / 'model.safetensors') != accepted['model_sha256']:
        raise ValueError('LLMDet Swin-L checkpoint SHA256 differs from accepted REC protocol')
    for relative, digest in accepted['files_sha256'].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'LLMDet accepted file hash differs: {path}')
    nltk_assets = ROOT / '.cache/llmdet_rec/nltk_data'
    for relative in ('corpora/stopwords.zip', 'tokenizers/punkt.zip',
                     'taggers/averaged_perceptron_tagger.zip'):
        if not (nltk_assets / relative).is_file():
            raise FileNotFoundError(nltk_assets / relative)

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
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
            raise ValueError(f'Empty LLMDet expression at FLIR record {index}')
        resolve_rgb(record[0])
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted LLMDet REC RGB history incomplete: {len(history)}')
    for index, (record, row) in enumerate(zip(test, history)):
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3])
                or row.get('gt_xyxy') != ground_truth(record)
                or 'candidate_query_ids' not in row or 'subject_token_map' not in row):
            raise ValueError(f'Accepted LLMDet author-REC history identity/selection mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), hashes, history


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


def measure_one(runtime, record, index, device, timed=False, profile=False):
    image_path = resolve_rgb(record[0])
    gt = ground_truth(record)
    started = time.perf_counter_ns() if timed else None
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(image_path, str(record[3]))
            torch.cuda.synchronize(device)
        result.update(count_profile_ops(trace))
    else:
        result = runtime(image_path, str(record[3]))
        torch.cuda.synchronize(device)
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
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test, hashes, history = load_plan()
    print(f'Preflight: LLMDet-L author REC RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUP}; batch=1; FP32/top30/spatial rerank; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    device_count = torch.cuda.device_count()
    print(f"CUDA diagnostic: visible={os.environ.get('CUDA_VISIBLE_DEVICES')!r}; "
          f'is_available={torch.cuda.is_available()}; device_count={device_count}', flush=True)
    if not torch.cuda.is_available() or device_count < 1:
        raise RuntimeError(f'No CUDA device visible to PyTorch: '
                           f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}, '
                           f'is_available={torch.cuda.is_available()}, device_count={device_count}')
    if args.smoke_only:
        runtime = Runtime(MODEL, 'cuda:0')
        result = measure_one(runtime, test[0][1], 0, torch.device('cuda:0'))
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; "
              f"pred_valid={not result['invalid']}; candidates={len(result['candidate_boxes'])}; "
              f"query_ids={len(result['candidate_query_ids'])}; box={result['pred_xyxy']}", flush=True)
        return
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/llmdet').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/llmdet_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/llmdet_rec_runtime.py', ROOT / 'scripts/evaluate_llmdet_rec.py',
                    ROOT / 'scripts/llmdet_rec_bootstrap.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='LLMDet-L (author REC selection; HF forward)', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        environment=packages, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one native Runtime load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; reuse same Runtime for fixed test index0 GMACs; no reload or extra warmup',
        measurement_boundary='full native Runtime call including image decode, author Pillow resize, processor, text-token map, HF Swin-L forward, subject-token mean/top30/spatial ranking and first selected box; CUDA synchronized; IoU and writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operations only; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, accepted_model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        started = time.perf_counter()
        runtime = Runtime(MODEL, 'cuda:0')
        torch.cuda.synchronize()
        parameter_count = runtime.parameter_count
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.model),
                            processor_instance_id=id(runtime.processor), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='all LLMDet-L Swin-L HF model parameters',
                            model_class=type(runtime.model).__name__, model_dtype=str(next(runtime.model.parameters()).dtype),
                            max_text_tokens=runtime.max_tokens, gpu=torch.cuda.get_device_name(0),
                            gpu_uuid=sampler.uuid, load_seconds=time.perf_counter() - started)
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
                if done % WARMUP == 0:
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
        summary = timing_summary(measured)
        summary.update(**runtime_info, wall_seconds=wall,
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                reserved_bytes=torch.cuda.max_memory_reserved(device)),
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
                                                for key in ('pred_xyxy', 'candidate_query_ids', 'subject_token_map')})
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
