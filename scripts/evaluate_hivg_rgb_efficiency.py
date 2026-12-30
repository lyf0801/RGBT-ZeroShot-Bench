#!/usr/bin/env python3
"""One-process RGB efficiency measurement for the accepted HiVG-L REC path."""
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
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HVG = ROOT / 'vendor/HiVG'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import torch
from PIL import Image
import torchvision
import torchvision.transforms.functional as TF

from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
WEIGHT = ROOT / 'checkpoints/hivg/extracted/mixup_pretraining_large/mixup/best_checkpoint.pth'
CLIP = ROOT / 'checkpoints/clip-vit-large-patch14'
SAVED_RGB = ROOT / 'runs/custom_official_rgb/hivg/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
SIZE = 224
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
EXPECTED_WEIGHT_SHA256 = '63c63126c76ffb77ccc016bd88ed4d2050b27c0463580791b50ef766e06588bc'
EXPECTED_CLIP_SHA256 = 'f1a17cdbe0f36fec524f5cafb1c261ea3bbbc13e346e0f74fc9eb0460dedd0d3'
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
    x, y, width, height = map(float, record[2])
    return [x, y, x + width, y + height]


def prepare_image(image):
    width, height = image.size
    scale = SIZE / max(width, height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    normalized = TF.normalize(TF.to_tensor(resized), MEAN, STD)
    pixels = torch.zeros(3, SIZE, SIZE)
    mask = torch.ones(SIZE, SIZE, dtype=torch.bool)
    top = round((SIZE - resized_height) / 2 - .1)
    left = round((SIZE - resized_width) / 2 - .1)
    pixels[:, top:top + resized_height, left:left + resized_width] = normalized
    mask[top:top + resized_height, left:left + resized_width] = False
    return pixels.unsqueeze(0), mask.unsqueeze(0), scale, left, top


def model_args():
    return SimpleNamespace(
        model='ViT-L/14', model_name='HiVG', imsize=SIZE, max_query_len=77,
        dataset='mixup', mixup_pretrain=True, warmup=False,
        enable_adaptive_weights=False, hi_lora_stage=0, clip_path=str(CLIP),
        vl_hidden_dim=768, vl_dropout=.1, vl_nheads=8, vl_dim_feedforward=2048,
        vl_enc_layers=6, vl_dec_layers=6, normalize_before=True,
        enable_ref_mlm=False, use_mask_loss=True)


def normalize_expression(record):
    return str(record[3]).replace('\n', ' ').strip()


def forward_one(model, nested_tensor_type, record, image, device, profile=False):
    original_width, original_height = image.size
    pixels, mask, scale, left, top = prepare_image(image)
    nested = nested_tensor_type(pixels.to(device), mask.to(device))
    phrase = normalize_expression(record)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                prediction, *_ = model(nested, [phrase])
            torch.cuda.synchronize(device)
    else:
        with torch.inference_mode():
            prediction, *_ = model(nested, [phrase])
        torch.cuda.synchronize(device)

    cx, cy, box_width, box_height = [float(value) for value in prediction[0].detach().cpu()]
    raw_cxcywh = [cx, cy, box_width, box_height]
    if not all(math.isfinite(value) for value in raw_cxcywh):
        pred_xyxy = None
    else:
        box = [(cx - box_width / 2) * SIZE, (cy - box_height / 2) * SIZE,
               (cx + box_width / 2) * SIZE, (cy + box_height / 2) * SIZE]
        pred_xyxy = [(box[0] - left) / scale, (box[1] - top) / scale,
                     (box[2] - left) / scale, (box[3] - top) / scale]
        pred_xyxy = [max(0, min(original_width, pred_xyxy[0])),
                     max(0, min(original_height, pred_xyxy[1])),
                     max(0, min(original_width, pred_xyxy[2])),
                     max(0, min(original_height, pred_xyxy[3]))]

    result = dict(width=original_width, height=original_height, input_phrase=phrase,
                  raw_cxcywh=raw_cxcywh, pred_xyxy=pred_xyxy,
                  resize_scale=scale, pad_left=left, pad_top=top,
                  processed_size=[SIZE, SIZE])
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
        result.update(
            status='partial' if macs else 'no_supported_mac_estimate',
            gmacs=macs / 1e9 if macs else None,
            gflops=2 * macs / 1e9 if macs else None,
            counted_mac_operators=sorted(MAC_OPERATORS),
            profiler_flops_by_operator=dict(counted),
            profiler_non_mac_flops_by_operator=dict(other),
            profiler_ops_without_flop_estimate=dict(omitted))
    return result


def load_plan():
    protocol = json.loads((SAVED_RGB / 'protocol.json').read_text())
    expected = {
        'method': 'HiVG-L (official mixup grounding pretraining)',
        'model': str(WEIGHT),
        'model_sha256': EXPECTED_WEIGHT_SHA256,
        'clip_model': str(CLIP),
        'input': 'official HiVG 224x224 long-side resize, center padding, ImageNet normalization',
        'prediction': 'official HiVG regression head, normalized cxcywh converted to original-image xyxy',
        'datasets': ['rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad'],
        'splits': ['train', 'val', 'test', 'testA', 'testB', 'testC'],
        'limit': None,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f'Accepted HiVG RGB protocol differs: {key}')
    if not WEIGHT.is_file() or sha256(WEIGHT) != EXPECTED_WEIGHT_SHA256:
        raise ValueError(f'HiVG checkpoint checksum mismatch: {WEIGHT}')
    if not CLIP.is_dir():
        raise FileNotFoundError(CLIP)
    clip_integrity = json.loads((CLIP / 'integrity_verified.json').read_text())
    if clip_integrity.get('revision') != '32bd64288804d66eefd0ccbe215aa642df71cc41':
        raise ValueError('Accepted CLIP ViT-L/14 revision differs')
    clip_weight = CLIP / 'pytorch_model.bin'
    if not clip_weight.is_file() or sha256(clip_weight) != EXPECTED_CLIP_SHA256:
        raise ValueError(f'CLIP ViT-L/14 checkpoint checksum mismatch: {clip_weight}')

    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, got {len(test)}')
    test_names = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train)
              if str(row[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmup requests')

    history = read_jsonl(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted HiVG FLIR/test RGB predictions incomplete: {len(history)}')
    for index, (record, old) in enumerate(zip(test, history)):
        expected_row = dict(index=index, filename=str(record[0]),
                            caption=normalize_expression(record), gt_xyxy=gt_box(record))
        if any(old.get(key) != value for key, value in expected_row.items()):
            raise ValueError(f'Accepted HiVG RGB identity differs at FLIR/test/{index}')
    sample = dict(index=0, filename=str(test[0][0]), caption=normalize_expression(test[0]), split='test')
    validate_profile_sample(sample)
    return protocol, train_path, test_path, warmup, list(enumerate(test)), history


def environment():
    expected_python = ROOT / '.venvs/visionllmv2/bin/python'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the accepted HiVG RGB interpreter: {expected_python}')
    versions = {}
    for package in ('torch', 'torchvision', 'Pillow', 'transformers', 'peft'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    import transformers
    expected_module = expected_python.parent.parent / f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/transformers/__init__.py'
    if not Path(transformers.__file__).samefile(expected_module):
        raise ValueError(f'Transformers imported outside the HiVG environment: {transformers.__file__}')
    return dict(versions=versions, executable=sys.executable, python=sys.version,
                torch=torch.__version__, torchvision=torchvision.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                module_files=dict(torch=torch.__file__, torchvision=torchvision.__file__,
                                  transformers=transformers.__file__),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def open_image(filename):
    path = IMAGE_ROOT / str(filename)
    with Image.open(path) as source:
        return source.convert('RGB')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    env = environment()
    protocol, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: HiVG-L RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; exact original 224x224 preprocessing and REC regression decode; '
          'fixed GMAC sample=test index0', flush=True)
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')

    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/hivg').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/hivg_rgb_efficiency.sh',
                    ROOT / 'scripts/evaluate_hivg.py']
    atomic_json(output / 'protocol.json', dict(
        method='HiVG-L', modality='RGB', accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB / 'protocol.json'),
        accepted_rgb_evaluator_sha256=sha256(ROOT / 'scripts/evaluate_hivg.py'),
        environment=env,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one model load; 20 image-disjoint train warmups; full FLIR/test timing; '
                  'same loaded model fixed test index0 profile; no reload or additional warmup',
        measurement_boundary='PIL file read/decode outside timer; original HiVG resize, normalization, '
                             'padding, H2D, model forward, output transfer and inverse box mapping inside; '
                             'CUDA synchronized; IoU and file writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from the full FLIR/test split',
        gmac_policy='one fixed FLIR/test index0 image-expression; supported matrix/convolution operators only; '
                    '1 GMAC = 1e9 MAC and 1 MAC = 2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}))

    sys.path.insert(0, str(HVG))
    from models import build_model
    from utils.misc import NestedTensor

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        model = build_model(model_args())
        checkpoint = torch.load(WEIGHT, map_location='cpu')
        state = checkpoint.get('model', checkpoint)
        missing, unexpected = model.load_state_dict(state, strict=False)
        model.to('cuda:0').eval()
        torch.cuda.synchronize()
        parameters = {id(parameter): parameter for parameter in model.parameters()}
        parameter_count = sum(parameter.numel() for parameter in parameters.values())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                       parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                       parameter_scope='all HiVG parameters; shared Parameter objects counted once',
                       checkpoint_epoch=checkpoint.get('epoch', 'na'),
                       checkpoint_missing_keys=len(missing), checkpoint_unexpected_keys=len(unexpected),
                       weight_dtype=str(next(model.parameters()).dtype),
                       model_class=type(model).__name__)
        atomic_json(output / 'runtime.json', dict(**runtime,
                    loading_seconds=time.perf_counter() - load_started,
                    gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        device = torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (_, record) in enumerate(warmup, 1):
                image = open_image(record[0])
                result = forward_one(model, NestedTensor, record, image, device)
                row = dict(index=done - 1, split='train', filename=str(record[0]),
                           caption=str(record[3]), **result)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                if done % 20 == 0 or done == WARMUP:
                    print(f'warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'
        sampler.set_phase(stage)
        measured = []
        measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (index, record) in enumerate(test, 1):
                image = open_image(record[0])
                torch.cuda.synchronize(device)
                begin = time.perf_counter_ns()
                result = forward_one(model, NestedTensor, record, image, device)
                torch.cuda.synchronize(device)
                result['request_seconds'] = (time.perf_counter_ns() - begin) / 1e9
                gt = gt_box(record)
                result.update(index=index, split='test', filename=str(record[0]),
                              caption=str(record[3]), gt_xyxy=gt,
                              iou=float(box_iou_float32(result['pred_xyxy'], gt))
                              if result['pred_xyxy'] is not None else 0.0)
                measured.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                if done % 20 == 0 or done == REQUESTS:
                    invalid = sum(row['pred_xyxy'] is None for row in measured)
                    acc50 = sum(row['iou'] >= .5 for row in measured) / done
                    acc70 = sum(row['iou'] >= .7 for row in measured) / done
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} Acc50={100*acc50:.2f} '
                          f'Acc70={100*acc70:.2f} invalid={invalid} '
                          f'elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall_seconds = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                     reserved_bytes=torch.cuda.max_memory_reserved(device))
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
            stream.writelines(json.dumps(row) + '\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**runtime, wall_seconds=wall_seconds, pytorch_peak_memory=peaks,
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, filename=str(record[0]),
                                     caption=normalize_expression(record), split='test'))
        profile = forward_one(model, NestedTensor, record, open_image(record[0]), device, profile=True)
        gt = gt_box(record)
        profile.update(index=index, split='test', filename=str(record[0]),
                       caption=str(record[3]), gt_xyxy=gt,
                       iou=float(box_iou_float32(profile['pred_xyxy'], gt))
                       if profile['pred_xyxy'] is not None else 0.0,
                       **runtime, fixed_sample=PROFILE_SAMPLE,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('input_phrase', 'raw_cxcywh', 'pred_xyxy')})
        profile_input = dict(profile)
        profile_input['status'] = profile.get('status', 'no_supported_mac_estimate')
        computed = single_sample_summary([profile_input])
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
