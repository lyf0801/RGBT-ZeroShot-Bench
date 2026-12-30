#!/usr/bin/env python3
"""One-process OneRef-L RGB efficiency run on the complete FLIR/test split."""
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
from evaluate_oneref import OREF, SPM, WEIGHT, ns, preprocess
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
HISTORY = ROOT / 'runs/custom_official_rgb/oneref/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
EXPECTED_WEIGHT_SHA256 = 'd1b8fef034275b06bbe1097d3f358f10fc51546690b9ee2f0b0507812bdfdeac'
EXPECTED_SPM_SHA256 = '6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4'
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
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        if target.is_file():
            return target
        for prefix in ('../../', '../../'):
            if str(target).startswith(prefix):
                relocated = ROOT.parents[1] / str(target)[len(prefix):]
                if relocated.is_file():
                    return relocated
    raise FileNotFoundError(path)


def environment():
    expected_python = ROOT / '.venvs/oneref_t_zenith/bin/python'
    if Path(sys.executable).absolute() != expected_python.absolute():
        raise ValueError(f'Use the configured OneRef interpreter: {expected_python}')
    expected = {'torch': '2.3.1+cu121', 'torchvision': '0.18.1', 'timm': '0.6.13',
                'Pillow': '12.0.0', 'numpy': '2.2.6', 'sentencepiece': '0.2.2'}
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected or torch.__version__ != expected['torch']:
        raise ValueError(f'OneRef RGB environment differs: expected {expected}, got {actual}; '
                         f'torch runtime={torch.__version__}')
    import torchvision
    import timm
    return dict(packages=actual, executable=sys.executable, python=sys.version,
                torch_file=torch.__file__, torchvision_file=torchvision.__file__,
                timm_file=timm.__file__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    if sha256(WEIGHT) != EXPECTED_WEIGHT_SHA256:
        raise ValueError(f'OneRef checkpoint SHA256 mismatch: {WEIGHT}')
    if sha256(SPM) != EXPECTED_SPM_SHA256:
        raise ValueError(f'OneRef tokenizer SHA256 mismatch: {SPM}')

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    train_hash, test_hash = sha256(train_path), sha256(test_path)
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} OneRef FLIR/test rows, got {len(test)}')

    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty OneRef expression at FLIR record {index}')
        resolve_rgb(record[0])

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted OneRef RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        caption = str(record[3]).replace('\n', ' ').strip().lower()
        identity = dict(index=index, filename=str(record[0]), caption=caption,
                        gt_xyxy=gt_box(record))
        if any(row.get(key) != value for key, value in identity.items()):
            raise ValueError(f'Accepted OneRef RGB identity mismatch at FLIR/test/{index}')
        pred = row.get('pred_xyxy')
        if not isinstance(pred, list) or len(pred) != 4:
            raise ValueError(f'Accepted OneRef RGB prediction is not one box at FLIR/test/{index}')
        expected_iou = box_iou_float32(pred, identity['gt_xyxy'])
        if not math.isfinite(float(row.get('iou', float('nan')))) or abs(float(row['iou']) - expected_iou) > 1e-5:
            raise ValueError(f'Accepted OneRef RGB IoU mismatch at FLIR/test/{index}')

    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    return train_path, test_path, warmup, list(enumerate(test)), {
        'train': train_hash, 'test': test_hash}


def load_model(device):
    sys.path.insert(0, str(OREF))
    import models.OneRef_model
    from timm.models import create_model

    model = create_model('beit3_large_patch16_384_grounding', sys_args=ns(None),
                         pretrained=False, drop_path_rate=0.0, vocab_size=64010,
                         checkpoint_activations=None)
    checkpoint = torch.load(WEIGHT, map_location='cpu', weights_only=False)
    state = checkpoint.get('model', checkpoint)
    loading = model.load_state_dict(state, strict=False)
    loading_info = dict(epoch=checkpoint.get('epoch'), missing_keys=list(loading.missing_keys),
                        unexpected_keys=list(loading.unexpected_keys))
    del checkpoint, state
    model.to(device).eval()
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError('OneRef RGB efficiency must retain the accepted FP32 model path')
    return model, loading_info


def request(model, record, index, device, timed=False, profile=False, split='test'):
    gt = gt_box(record)
    image_path = resolve_rgb(record[0])
    started = time.perf_counter_ns() if timed else None

    def infer():
        from PIL import Image
        with Image.open(image_path) as source:
            image_tensor, image_mask = preprocess(source.convert('RGB'))
        phrase = str(record[3]).replace('\n', ' ').strip().lower()
        with torch.inference_mode():
            prediction, *_ = model(image_tensor.to(device), image_mask.to(device), [phrase])
        cx, cy, width, height = [float(value) for value in prediction[0].detach().cpu()]
        box = [(cx - width / 2) * 384, (cy - height / 2) * 384,
               (cx + width / 2) * 384, (cy + height / 2) * 384]
        box = [max(0.0, min(384.0, value)) for value in box]
        # Match the RGB evaluator's second image read and inverse resize/padding map.
        with Image.open(image_path) as original:
            original_width, original_height = original.size
        scale = 384 / max(original_width, original_height)
        resized_width = round(original_width * scale)
        resized_height = round(original_height * scale)
        left = round((384 - resized_width) / 2 - .1)
        top = round((384 - resized_height) / 2 - .1)
        predicted = [(box[0] - left) / scale, (box[1] - top) / scale,
                     (box[2] - left) / scale, (box[3] - top) / scale]
        return dict(raw_cxcywh=[cx, cy, width, height], pred_xyxy=predicted,
                    width=original_width, height=original_height,
                    input_phrase=phrase, score=1.0)

    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = infer()
            torch.cuda.synchronize(device)
        result.update(count_profile_ops(trace))
    else:
        result = infer()
        torch.cuda.synchronize(device)
    request_seconds = (time.perf_counter_ns() - started) / 1e9 if timed else None

    box = result['pred_xyxy']
    valid = (len(result['raw_cxcywh']) == 4
             and all(math.isfinite(value) for value in result['raw_cxcywh'])
             and len(box) == 4 and all(math.isfinite(value) for value in box)
             and box[2] > box[0] and box[3] > box[1])
    row = dict(index=index, split=split, filename=str(record[0]),
               caption=str(record[3]), gt_xyxy=gt)
    row.update(result)
    row.update(pred_xyxy=box if valid else None, invalid=not valid,
               iou=box_iou_float32(box, gt) if valid else 0.0)
    if timed:
        row['request_seconds'] = request_seconds
    return row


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    packages = environment()
    train_path, test_path, warmup, test, annotation_hashes = load_plan()
    print(f'Preflight: OneRef-L RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; original FP32/384/BEiT-3 REC; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one GPU with CUDA_VISIBLE_DEVICES; '
                           f'visible device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/oneref').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__), ROOT / 'scripts/custom_tasks/oneref_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_oneref.py',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py',
                    ROOT / 'scripts/rexseek_resume.py', ROOT / 'scripts/verify_mllm_zero_shot.py',
                    ROOT / 'vendor/OneRef/models/OneRef_model.py', ROOT / 'vendor/OneRef/models/BEiT3.py',
                    ROOT / 'vendor/OneRef/models/Encoder.py', ROOT / 'vendor/OneRef/models/modeling_utils.py']
    atomic_json(output / 'protocol.json', dict(
        method='OneRef-L official REC mixup UNC+G', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        checkpoint_sha256=sha256(WEIGHT), tokenizer_sha256=sha256(SPM), environment=packages,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        execution='one FP32 OneRef model load; 20 image-disjoint FLIR/train warmups; '
                  'all FLIR/test requests timed; reuse same model for fixed FLIR/test index0 GMAC profile; '
                  'no model reload, reseeding, or extra warmup',
        measurement_boundary='same RGB request path as evaluate_oneref.py: two PIL image reads, '
                             'native 384 resize/center pad/ImageNet normalization, BEiT-3 grounding forward, '
                             'native normalized cxcywh decode and inverse resize/pad; synchronized latency; '
                             'IoU and JSON writes excluded',
        model_precision='FP32; no autocast or quantization', input_size='long side 384, center padded to 384x384',
        prompt_policy='str(expression).replace(newline, space).strip().lower(); original RGB evaluator behavior',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        invalid_policy='nonfinite or nonpositive-area final xyxy box; reported only, no box selection or GT use',
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': annotation_hashes['train'], 'test': annotation_hashes['test']}}))

    if args.smoke_only:
        model = None
        try:
            model, loading = load_model(device)
            row = request(model, test[0][1], 0, device)
            profile = request(model, test[0][1], 0, device, profile=True)
            profile_summary = single_sample_summary([profile])
            atomic_json(output / 'smoke_summary.json', dict(
                gpu=torch.cuda.get_device_name(0), checkpoint_loading=loading,
                valid_box=not row['invalid'], pred_xyxy=row['pred_xyxy'],
                fixed_sample_gmac_status=profile_summary['successfully_traced'],
                gmacs=profile.get('gmacs')))
            print(f"OneRef GPU smoke passed: {torch.cuda.get_device_name(0)}; "
                  f"checkpoint_missing={len(loading['missing_keys'])}; "
                  f"checkpoint_unexpected={len(loading['unexpected_keys'])}; "
                  f"valid_box={not row['invalid']}; pred_xyxy={row['pred_xyxy']}; "
                  f"fixed_sample_gmac_status={profile_summary['attempted']}/"
                  f"{profile_summary['successfully_traced']}; gmacs={profile.get('gmacs')}", flush=True)
        except BaseException as error:
            atomic_json(output / 'smoke_failure.json', dict(error=repr(error),
                        traceback=traceback.format_exc()))
            raise
        return

    sampler = NvmlSampler()
    sampler_closed = False
    runtime = None
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        model, loading = load_model(device)
        runtime = model
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='unique parameters returned by native model.parameters()',
                            model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                            checkpoint_loading=loading, gpu=torch.cuda.get_device_name(0),
                            gpu_uuid=sampler.uuid, load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, record, index, device, split='train')
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == WARMUP:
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
                row = request(model, record, index, device, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == REQUESTS:
                    os.fsync(stream.fileno())
                    invalid = sum(item['invalid'] for item in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/done:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/done:.2f} '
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
        invalid_count = sum(row['invalid'] for row in measured)
        summary.update(**runtime_info, wall_seconds=wall, invalid=invalid_count,
                       invalid_rate=invalid_count / len(measured),
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                reserved_bytes=torch.cuda.max_memory_reserved(device)),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        profile = request(model, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('raw_cxcywh', 'pred_xyxy')})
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
