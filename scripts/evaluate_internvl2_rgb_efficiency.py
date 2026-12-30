#!/usr/bin/env python3
"""One-process RGB efficiency measurement for the accepted InternVL2-8B REC path."""
import argparse
from collections import Counter
import hashlib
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
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import torch
from PIL import Image

from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
MODEL = ROOT / 'checkpoints/internvl2-8b'
SAVED_RGB = ROOT / 'runs/custom_official_rgb/internvl2/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
IMAGE_SIZE = 448
MAX_TILES = 12
REVISION = '6fb9ad6924f69424e57fab2ab061d707688f0296'
FLASH_VERSION = '2.8.3'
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


def decode_boxes(text, width, height):
    # Exact parser used by the accepted RGB evaluator: first bracketed xyxy;
    # values in 0..1000 are mapped to the original image coordinates.
    matches = re.findall(r'\[*\[(.*?),(.*?),(.*?),(.*?)\]\]*', text)
    if not matches:
        return None, 'no_native_box'
    try:
        coords = [float(value) for value in matches[0]]
    except (TypeError, ValueError):
        return None, 'malformed_native_box'
    if not all(math.isfinite(value) for value in coords):
        return None, 'nonfinite_native_box'
    if sum(coords) >= 4:
        coords = [value / 1000 for value in coords]
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None, 'out_of_range_or_degenerate'
    return [x1 * width, y1 * height, x2 * width, y2 * height], None


def prompt_for(record):
    expression = ' '.join(str(record[3]).split())
    return f'Please provide the bounding box coordinate of the region this sentence describes: <ref>{expression}</ref>'


def build_pixels(image, build_transform, dynamic_preprocess):
    transform = build_transform(input_size=IMAGE_SIZE)
    tiles = dynamic_preprocess(image, image_size=IMAGE_SIZE, use_thumbnail=True, max_num=MAX_TILES)
    return torch.stack([transform(tile) for tile in tiles])


def forward_one(model, tokenizer, image, record, device, build_transform, dynamic_preprocess, profile=False):
    width, height = image.size
    prompt = prompt_for(record)
    pixels = build_pixels(image, build_transform, dynamic_preprocess).to(device=device, dtype=torch.bfloat16)
    generation = dict(do_sample=False, num_beams=1, max_new_tokens=100, min_new_tokens=1)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                response = model.chat(tokenizer, pixels, prompt, generation)
            torch.cuda.synchronize(device)
    else:
        with torch.inference_mode():
            response = model.chat(tokenizer, pixels, prompt, generation)
        torch.cuda.synchronize(device)
    pred, parse_error = decode_boxes(response, width, height)
    result = dict(width=width, height=height, num_tiles=int(pixels.shape[0]), tile_size=IMAGE_SIZE,
                  prompt=prompt, response=response, pred_xyxy=pred, parse_error=parse_error,
                  input_phrase=' '.join(str(record[3]).split()), processed_size=[int(pixels.shape[-2]), int(pixels.shape[-1])])
    if profile:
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
        result.update(status='partial' if macs else 'no_supported_mac_estimate',
                      gmacs=macs / 1e9 if macs else None,
                      gflops=2 * macs / 1e9 if macs else None,
                      counted_mac_operators=sorted(MAC_OPERATORS),
                      profiler_flops_by_operator=dict(counted),
                      profiler_non_mac_flops_by_operator=dict(other),
                      profiler_ops_without_flop_estimate=dict(omitted))
    return result


def environment():
    expected_python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the accepted InternVL2 RGB interpreter: {expected_python}')
    expected = {'torch': '2.8.0', 'transformers': '4.44.2', 'timm': '1.0.16', 'accelerate': '1.11.0'}
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected:
        raise ValueError(f'Accepted InternVL2 RGB environment differs: expected {expected}, got {actual}')
    import transformers
    allowed_transformers = ROOT / '.venvs/internvl25/lib/python3.12/site-packages'
    expected_module = allowed_transformers / 'transformers/__init__.py'
    if not Path(transformers.__file__).samefile(expected_module):
        raise ValueError(f'Transformers imported outside InternVL2 environment: {transformers.__file__}')
    import flash_attn
    if flash_attn.__version__ != FLASH_VERSION:
        raise ValueError(f'Accepted FlashAttention2 version differs: {flash_attn.__version__}')
    return dict(packages=actual, flash_attention=flash_attn.__version__, executable=sys.executable,
                python=sys.version, torch=torch.__version__, torch_file=torch.__file__,
                transformers_file=transformers.__file__, flash_attention_file=flash_attn.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    accepted = json.loads((SAVED_RGB / 'protocol.json').read_text())
    required = dict(
        model='OpenGVLab/InternVL2-8B', revision=REVISION, input_modality='RGB',
        preprocessing='official RGB ImageNet normalization; 448px dynamic tiles max_num=12 plus thumbnail',
        prompt='Please provide the bounding box coordinate of the region this sentence describes: <ref>{expression}</ref>',
        output='official REC first native bracketed xyxy, /1000 if sum>=4; no GT selection',
        precision='BF16', generation=dict(do_sample=False, max_new_tokens=100, min_new_tokens=1, num_beams=1),
        attention='official use_flash_attn=True; vision FlashAttention and InternLM2FlashAttention2; eager fallback forbidden',
        limit=None)
    for key, value in required.items():
        if accepted.get(key) != value:
            raise ValueError(f'Accepted InternVL2 RGB protocol differs: {key}')
    if accepted.get('flash_attention_version') != FLASH_VERSION:
        raise ValueError('Accepted InternVL2 FlashAttention2 version differs')
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text())
    if integrity != accepted.get('checkpoint_integrity'):
        raise ValueError('InternVL2 checkpoint manifest differs from accepted RGB run')
    for name, digest in integrity['sha256'].items():
        path = MODEL / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'InternVL2 checkpoint checksum mismatch: {path}')
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    if sha256(train_path) != accepted['annotations'][f'{DATASET}/train'] or sha256(test_path) != accepted['annotations'][f'{DATASET}/test']:
        raise ValueError('FLIR train/test annotations changed since accepted RGB run')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, got {len(test)}')
    test_names = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train) if str(row[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmup requests')
    history = read_jsonl(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted InternVL2 FLIR/test RGB predictions incomplete: {len(history)}')
    for index, (record, old) in enumerate(zip(test, history)):
        if old.get('index') != index or old.get('filename') != record[0] or old.get('caption') != str(record[3]) or old.get('gt_xyxy') != gt_box(record):
            raise ValueError(f'Accepted InternVL2 RGB identity differs at FLIR/test/{index}')
        decoded, _ = decode_boxes(old['response'], old['width'], old['height'])
        if decoded != old.get('pred_xyxy'):
            raise ValueError(f'Accepted InternVL2 RGB parser differs at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]), caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), history


def read_image(filename):
    path = IMAGE_ROOT / str(filename)
    if not path.is_file() and path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            path = ROOT.parents[1] / target[len(prefix):]
    with Image.open(path) as source:
        return source.convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: InternVL2-8B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; official dynamic448/BF16/FlashAttention2/greedy100; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/internvl2').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from internvl2_preprocess import build_transform, dynamic_preprocess
    from transformers import AutoModel, AutoTokenizer
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/internvl2_rgb_efficiency.sh',
                    ROOT / 'scripts/evaluate_internvl2.py', ROOT / 'scripts/internvl2_preprocess.py']
    atomic_json(output / 'protocol.json', dict(
        method='InternVL2-8B', modality='RGB', accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB / 'protocol.json'),
        accepted_rgb_evaluator_sha256=sha256(ROOT / 'scripts/evaluate_internvl2.py'),
        environment=packages, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one model/tokenizer load; 20 image-disjoint train warmups; full FLIR/test timing; same loaded model fixed test index0 profile; no reload or additional warmup',
        measurement_boundary='PIL file read/decode outside timer; native dynamic tile preprocessing, H2D, model.chat and output decode inside; CUDA synchronized; IoU and writes outside',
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
        model, loading = AutoModel.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16,
            trust_remote_code=True, use_flash_attn=True, low_cpu_mem_usage=True,
            local_files_only=True, output_loading_info=True)
        if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError(f'InternVL2 checkpoint loading mismatch: {loading}')
        model = model.eval().to('cuda:0')
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, use_fast=False, local_files_only=True)
        torch.cuda.synchronize()
        unique = {id(parameter): parameter for parameter in model.parameters()}
        parameter_count = sum(parameter.numel() for parameter in unique.values())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), tokenizer_instance_id=id(tokenizer),
                       model_load_count=1, parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                       parameter_scope='all InternVL2 parameters; shared Parameter objects counted once',
                       model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                       attention='official use_flash_attn=True', checkpoint_loading=loading)
        atomic_json(output / 'runtime.json', dict(**runtime, loading_seconds=time.perf_counter() - load_started,
                    gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        device = torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'; sampler.set_phase(stage); warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (_, record) in enumerate(warmup, 1):
                result = forward_one(model, tokenizer, read_image(record[0]), record, device, build_transform, dynamic_preprocess)
                stream.write(json.dumps(dict(index=done - 1, split='train', filename=str(record[0]), caption=str(record[3]), **result), ensure_ascii=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == WARMUP:
                    print(f'warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'; sampler.set_phase(stage); measured = []; measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (index, record) in enumerate(test, 1):
                image = read_image(record[0]); torch.cuda.synchronize(device); begin = time.perf_counter_ns()
                result = forward_one(model, tokenizer, image, record, device, build_transform, dynamic_preprocess)
                torch.cuda.synchronize(device); result['request_seconds'] = (time.perf_counter_ns() - begin) / 1e9
                gt = gt_box(record); result.update(index=index, split='test', filename=str(record[0]), caption=str(record[3]), gt_xyxy=gt,
                    iou=float(box_iou_float32(result['pred_xyxy'], gt)) if result['pred_xyxy'] is not None else 0.0)
                measured.append(result); stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == REQUESTS:
                    invalid = sum(row['pred_xyxy'] is None for row in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} Acc50={100*sum(row["iou"] >= .5 for row in measured)/done:.2f} Acc70={100*sum(row["iou"] >= .7 for row in measured)/done:.2f} invalid={invalid} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall = time.perf_counter() - measure_started; sampler.set_phase('measure_finished'); sampler.stop(); nvml = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(device), reserved_bytes=torch.cuda.max_memory_reserved(device))
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
            stream.writelines(json.dumps(row) + '\n' for row in sampler.samples); stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed = True
        summary = timing_summary(measured); summary.update(**runtime, wall_seconds=wall, pytorch_peak_memory=peaks, nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'; index, record = test[0]; validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        profile = forward_one(model, tokenizer, read_image(record[0]), record, device, build_transform, dynamic_preprocess, profile=True)
        gt = gt_box(record); profile.update(index=index, split='test', filename=str(record[0]), caption=str(record[3]), gt_xyxy=gt,
            iou=float(box_iou_float32(profile['pred_xyxy'], gt)) if profile['pred_xyxy'] is not None else 0.0, **runtime, fixed_sample=PROFILE_SAMPLE,
            timing_prediction_equal={key: profile.get(key) == measured[0].get(key) for key in ('input_phrase', 'prompt', 'pred_xyxy')})
        profile_for_summary = dict(profile); profile_for_summary['status'] = profile.get('status', 'no_supported_mac_estimate')
        computed = single_sample_summary([profile_for_summary]); computed.update(profile); atomic_json(output / 'profile_summary.json', computed)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error), traceback=traceback.format_exc(), complete_formal_result=False)); raise
    finally:
        if not sampler_closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__':
    main()
