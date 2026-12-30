#!/usr/bin/env python3
"""One-process LION-FlanT5-XXL RGB efficiency measurement on FLIR/test."""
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
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'),
                str(ROOT / '.venvs/lion_t_zenith/lib/python3.10/site-packages'),
                str(ROOT / 'vendor/JiuTian-LION')]

import torch

from datasets.rgbt_grounding import split_path
from lion_runtime import LionRuntime, SOURCE_COMMIT, WEIGHT_REVISION, T5_REVISION
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
CHECKPOINT = ROOT / 'checkpoints/lion-flant5-xxl'
WEIGHTS = CHECKPOINT / 'LION-FlanT5-XXL.pth'
ACCEPTED = ROOT / 'configs/efficiency/lion.json'
HISTORY = ROOT / 'runs/custom_official_rgb/lion/full'
CONFIG = ROOT / 'configs/lion_flant5xxl.yaml'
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
        raise ValueError(f'Use the configured LION interpreter: {expected_python}')
    packages = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'mmcv', 'timm', 'accelerate', 'numpy', 'Pillow', 'omegaconf')}
    if packages['torch'] != '2.3.1+cu121' or packages['transformers'] != '4.42.4':
        raise ValueError(f'Unexpected LION environment: {packages}')
    import transformers
    return dict(packages=packages, executable=sys.executable, python=sys.version,
                torch=torch.__version__, transformers_file=transformers.__file__,
                cuda=torch.version.cuda, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def verify_files(accepted):
    if accepted.get('model') != 'JiuTian-LION FlanT5-XXL':
        raise ValueError('Unexpected accepted LION identity')
    if accepted.get('official_source_commit') != SOURCE_COMMIT:
        raise ValueError('Accepted LION source commit differs from the native runtime')
    if accepted.get('official_weight_revision') != WEIGHT_REVISION or accepted.get('flan_t5_revision') != T5_REVISION:
        raise ValueError('Accepted LION model revisions differ from the native runtime')
    actual_commit = subprocess.check_output(
        ['git', '-C', str(ROOT / 'vendor/JiuTian-LION'), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != SOURCE_COMMIT:
        raise ValueError(f'Unexpected official LION source commit: {actual_commit}')
    weight_manifest = json.loads((CHECKPOINT / 'integrity_verified.json').read_text())
    if weight_manifest.get('revision') != WEIGHT_REVISION or sha256(WEIGHTS) != accepted['official_weight_sha256']:
        raise ValueError('Official LION weight integrity differs from accepted RGB protocol')
    t5_manifest = json.loads((ROOT / 'checkpoints/flan-t5-xxl/integrity_verified.json').read_text())
    if t5_manifest.get('revision') != T5_REVISION or len(t5_manifest.get('sha256', {})) < 5:
        raise ValueError('FlanT5-XXL checkpoint manifest differs from accepted RGB protocol')
    assets = {
        'EVA-ViT-G': sha256(ROOT / 'checkpoints/groundinggpt-aux/eva_vit_g.pth'),
        'RAM-Swin-Large': json.loads((CHECKPOINT / 'ram_provenance.json').read_text())['sha256'],
        'BERT-base-uncased': sha256(ROOT / 'checkpoints/bert-base-uncased/pytorch_model.bin'),
    }
    if assets != accepted['auxiliary_models']:
        raise ValueError('LION auxiliary checkpoint hashes differ from accepted RGB protocol')
    for relative, digest in accepted.get('official_source_sha256', {}).items():
        path = ROOT / 'vendor/JiuTian-LION' / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Official LION source differs: {path}')
    return weight_manifest, t5_manifest, assets, actual_commit


def load_plan():
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    if sha256(HISTORY / 'protocol.json') != sha256(ACCEPTED):
        raise ValueError('Full RGB LION protocol differs from the accepted RGB efficiency protocol')
    weights, t5, assets, commit = verify_files(accepted)
    train_path = split_path(ANNOTATIONS, 'rgbtvg_flir', 'train')
    test_path = split_path(ANNOTATIONS, 'rgbtvg_flir', 'test')
    annotation_hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in annotation_hashes.items():
        if accepted['annotations'][f'rgbtvg_flir/{split}'] != digest:
            raise ValueError(f'Accepted LION FLIR/{split} annotation hash differs')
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
            raise ValueError(f'Empty LION expression at FLIR record {index}')
        resolve_rgb(record[0])
    history = read_jsonl(HISTORY / 'rgbtvg_flir/test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted LION RGB history incomplete: {len(history)}')
    for index, (record, row) in enumerate(zip(test, history)):
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt_box(record)):
            raise ValueError(f'Accepted LION RGB history identity mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), annotation_hashes, weights, t5, assets, commit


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
    gt = gt_box(record)
    pred = result.get('pred_xyxy')
    result.update(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
                  gt_xyxy=gt, iou=float(box_iou_float32(pred, gt)) if pred else 0.0,
                  invalid=pred is None)
    if timed:
        result['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return result


def relocated_config(output):
    from omegaconf import OmegaConf
    config = OmegaConf.load(CONFIG)
    config.model.bert_model = str(ROOT / 'checkpoints/bert-base-uncased')
    config.model.vit_model = str(ROOT / 'checkpoints/groundinggpt-aux/eva_vit_g.pth')
    config.model.llm_model = str(ROOT / 'checkpoints/flan-t5-xxl')
    config.model.ram_model = str(ROOT / 'checkpoints/ram_swin_large_14m.pth')
    config.model.pretrained = str(WEIGHTS)
    target = output / 'runtime_config.yaml'
    OmegaConf.save(config, target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test, hashes, weights, t5, assets, commit = load_plan()
    print(f'Preflight: LION-FlanT5-XXL RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; original FP32/EVA-FP16/RAM-FP32 path; beam5/max256; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/lion').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    config_path = relocated_config(output)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/lion_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/lion_runtime.py', ROOT / 'scripts/evaluate_lion.py',
                    ROOT / 'scripts/rexseek_resume.py', ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py', CONFIG]
    atomic_json(output / 'protocol.json', dict(
        method='LION-FlanT5-XXL', modality='RGB', accepted_rgb_root=str(HISTORY),
        accepted_rgb_protocol_sha256=sha256(ACCEPTED), environment=packages,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        relocated_runtime_config=str(config_path), relocated_runtime_config_sha256=sha256(config_path),
        official_source_commit=commit, official_weight_manifest=weights, flan_t5_manifest=t5,
        auxiliary_model_hashes=assets,
        execution='one native LionRuntime load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; reuse same runtime for fixed test index0 GMACs; no reload or extra warmup',
        measurement_boundary='full LionRuntime request including image decode, 224 transform, RAM tag generation, LION beam-search generation, coordinate parse and native output; CUDA synchronized; IoU and writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operations only; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = LionRuntime('cuda:0', config_path, WEIGHTS)
        torch.cuda.synchronize()
        parameters = {id(parameter): parameter for parameter in runtime.model.parameters()}
        parameter_count = sum(parameter.numel() for parameter in parameters.values())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.model),
                            model_load_count=1, parameter_count=parameter_count,
                            parameter_count_b=parameter_count / 1e9,
                            parameter_scope='all unique LION model parameters including FlanT5, EVA, QFormer and RAM',
                            model_class=type(runtime.model).__name__,
                            model_dtype='mixed: FlanT5 BF16, EVA FP16, RAM FP32',
                            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - load_started)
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
                                                for key in ('pred_xyxy', 'response', 'tags')})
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
