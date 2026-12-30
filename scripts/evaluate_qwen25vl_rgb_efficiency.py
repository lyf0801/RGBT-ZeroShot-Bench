#!/usr/bin/env python3
"""Measure Qwen2.5-VL-7B RGB efficiency on complete FLIR/test."""
import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import torch

from datasets.rgbt_grounding import split_path
from evaluate_qwen import processor_inputs
from qwen_rec_io import decode_single_box, image_path, load_image, model_spec, sha256
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
CHECKPOINT = ROOT / 'checkpoints/qwen2.5-vl-7b-instruct'
HISTORY = ROOT / 'runs/custom_official_rgb/qwen25vl/full'
ACCEPTED_PROTOCOL = HISTORY / 'protocol.json'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
EXPECTED = {'torch': '2.8.0', 'transformers': '4.57.1', 'accelerate': '1.11.0', 'Pillow': '12.3.0'}
PROMPT = 'Locate the object that matches the description "{ref_sentence}" in the image. Report bbox coordinates in JSON format.'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
SPEC = model_spec('qwen25vl', '7b')


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL: {path}')
    return [json.loads(line) for line in raw.splitlines()]


def profile_ops(trace):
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


def environment():
    versions = {name: importlib.metadata.version(name) for name in EXPECTED}
    if versions != EXPECTED or torch.__version__.split('+', 1)[0] != EXPECTED['torch']:
        raise ValueError(f'Qwen2.5-VL accepted environment mismatch: expected={EXPECTED}, '
                         f'got={versions}, torch={torch.__version__}')
    import transformers
    return dict(packages=versions, python=sys.executable, python_version=sys.version,
                torch=torch.__version__, torch_file=torch.__file__,
                transformers_file=transformers.__file__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    accepted = json.loads(ACCEPTED_PROTOCOL.read_text(encoding='utf-8'))
    if (accepted.get('schema'), accepted.get('family'), accepted.get('size'), accepted.get('modality')) != (
            'qwen-single-target-rec-v4', 'qwen25vl', '7b', 'RGB'):
        raise ValueError('Qwen2.5-VL accepted RGB protocol identity differs')
    model = accepted.get('model', {})
    if (model.get('repo'), model.get('revision')) != (SPEC['repo'], SPEC['revision']):
        raise ValueError('Accepted Qwen2.5-VL model revision differs')
    if accepted.get('prompt') != PROMPT:
        raise ValueError('Accepted Qwen2.5-VL task prompt differs')
    if accepted.get('generation') != dict(do_sample=False, num_beams=1, max_new_tokens=256, use_cache=True):
        raise ValueError('Accepted Qwen2.5-VL generation settings differ')
    if accepted.get('precision') != 'torch.bfloat16, no quantization, single GPU full replica':
        raise ValueError('Accepted Qwen2.5-VL precision differs')
    if accepted.get('preprocessing') != ('AutoProcessor.apply_chat_template(messages, tokenize=True, return_dict=True, '
                                         'return_tensors=pt); native defaults; no qwen_vl_utils preliminary resize'):
        raise ValueError('Accepted Qwen2.5-VL preprocessing differs')
    if accepted.get('processor_implementation') != 'use_fast=False; pinned checkpoint slow processor class':
        raise ValueError('Accepted Qwen2.5-VL processor mode differs')
    if accepted.get('native_coordinate_system') != 'model_input_pixels':
        raise ValueError('Accepted Qwen2.5-VL coordinate contract differs')
    if any(accepted.get('runtime_versions', {}).get(name) != version for name, version in EXPECTED.items()):
        raise ValueError(f'Accepted Qwen2.5-VL runtime versions differ: {accepted.get("runtime_versions")}')

    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != model.get('pinned_integrity'):
        raise ValueError('Qwen2.5-VL checkpoint integrity manifest differs from accepted RGB')
    for relative, digest in model['metadata_sha256'].items():
        if sha256(CHECKPOINT / relative) != digest:
            raise ValueError(f'Qwen2.5-VL checkpoint metadata hash mismatch: {relative}')
    shard_names = sorted(set(json.loads((CHECKPOINT / 'model.safetensors.index.json').read_text())['weight_map'].values()))
    if shard_names != model['weight_names']:
        raise ValueError('Qwen2.5-VL weight shard list differs from accepted RGB')
    if any(not integrity.get('sha256', {}).get(name) or not (CHECKPOINT / name).is_file() for name in shard_names):
        raise ValueError('Qwen2.5-VL has a missing or unpinned weight shard')

    env = environment()
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    for split, path in (('train', train_path), ('test', test_path)):
        if accepted['annotations'][f'{DATASET}/{split}']['sha256'] != sha256(path):
            raise ValueError(f'Accepted FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUPS]
    if len(warmup) != WARMUPS:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted RGB FLIR/test is incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        gt = gt_box(record)
        if (row.get('index') != index or row.get('filename') != str(record[0])
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt):
            raise ValueError(f'Accepted Qwen2.5-VL RGB identity differs at test/{index}')
        if row.get('prompt') != PROMPT.format(ref_sentence=str(record[3])):
            raise ValueError(f'Accepted Qwen2.5-VL RGB prompt differs at test/{index}')
        geometry = row.get('input_geometry', {})
        decoded = decode_single_box(row['response'], row['width'], row['height'],
                                    SPEC['coordinate_system'], geometry.get('model_input_width'),
                                    geometry.get('model_input_height'))
        if row.get('truncated'):
            decoded.update(pred_xyxy=None, parse_error='generation_length_limit')
        if any(row.get(key) != value for key, value in decoded.items()):
            raise ValueError(f'Accepted Qwen2.5-VL RGB decoder differs at test/{index}')
        score = float(box_iou_float32(decoded.get('pred_xyxy'), gt)) if decoded.get('pred_xyxy') is not None else 0.0
        if abs(score - float(row['iou'])) > 1e-6:
            raise ValueError(f'Accepted Qwen2.5-VL RGB IoU differs at test/{index}')
    for index, record in warmup + list(enumerate(test)):
        image_path(DATA / 'image_data', str(record[0]), 'RGB', ROOT)
        if not str(record[3]).strip():
            raise ValueError(f'Empty Qwen2.5-VL expression at index {index}')
    return accepted, env, train_path, test_path, warmup, list(enumerate(test)), history


class Runtime:
    def __init__(self, device):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        self.processor = AutoProcessor.from_pretrained(str(CHECKPOINT), local_files_only=True, use_fast=False)
        self.model, self.loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(CHECKPOINT), torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            device_map={'': str(self.device)}, local_files_only=True, output_loading_info=True)
        if any(self.loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError('Strict Qwen2.5-VL checkpoint loading failed: ' + str(self.loading))
        self.model.eval().requires_grad_(False)
        self.request_count = 0

    @torch.inference_mode()
    def request(self, record, index, split='test', timed=False, profile=False):
        image_file = image_path(DATA / 'image_data', str(record[0]), 'RGB', ROOT)
        image, pixel_hash = load_image(image_file, 'RGB')
        width, height = image.size
        inputs, rendered = processor_inputs(self.processor, image, str(record[3]), PROMPT)
        grid = inputs.get('image_grid_thw')
        geometry = dict(model_input_width=int(grid[0, 2]) * self.processor.image_processor.patch_size,
                        model_input_height=int(grid[0, 1]) * self.processor.image_processor.patch_size,
                        original_size=[width, height], image_grid_thw=grid.tolist(),
                        pixel_values_shape=list(inputs['pixel_values'].shape),
                        input_tokens=int(inputs['input_ids'].shape[-1]))
        inputs = inputs.to(self.device)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter_ns() if timed else None

        def infer():
            output = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                         max_new_tokens=256, use_cache=True)
            generated = output[:, inputs.input_ids.shape[1]:]
            response = self.processor.batch_decode(generated, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False)[0]
            decoded = decode_single_box(response, width, height, SPEC['coordinate_system'],
                                        geometry['model_input_width'], geometry['model_input_height'])
            truncated = generated.shape[1] >= 256
            if truncated:
                decoded.update(pred_xyxy=None, parse_error='generation_length_limit')
            return generated, response, decoded, truncated

        if profile:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    with_flops=True, record_shapes=False, profile_memory=False) as trace:
                generated, response, decoded, truncated = infer()
                torch.cuda.synchronize(self.device)
            computed = profile_ops(trace)
        else:
            generated, response, decoded, truncated = infer()
            torch.cuda.synchronize(self.device)
            computed = {}
        elapsed = (time.perf_counter_ns() - started) / 1e9 if timed else None
        gt = gt_box(record)
        pred = decoded.get('pred_xyxy')
        iou = float(box_iou_float32(pred, gt)) if pred is not None else 0.0
        row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
                   gt_xyxy=gt, width=width, height=height, input_pixels_sha256=pixel_hash,
                   prompt=PROMPT.format(ref_sentence=str(record[3])), actual_chat_prompt=rendered,
                   response=response, response_token_ids=generated[0].cpu().tolist(),
                   output_tokens=int(generated.shape[1]), truncated=truncated,
                   input_geometry=geometry, coordinate_provenance=SPEC['coordinate_provenance'],
                   **decoded, iou=iou, **computed)
        if timed:
            row['request_seconds'] = elapsed
        self.request_count += 1
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    accepted, env, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: Qwen2.5-VL-7B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; '
          'batch=1; accepted BF16/SDPA/slow native processor/greedy256/model-input-pixel coordinates; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one GPU; visible device_count={torch.cuda.device_count()}')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/qwen25vl').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT / 'scripts/custom_tasks/qwen25vl_rgb_efficiency_zenith.sh',
               ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_qwen.py',
               ROOT / 'scripts/qwen_rec_io.py', ROOT / 'scripts/rgb_efficiency_support.py',
               ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='Qwen2.5-VL-7B aligned single-target RGB REC', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(ACCEPTED_PROTOCOL),
        environment=env, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in sources},
        checkpoint_integrity=accepted['model']['pinned_integrity'],
        prompt=accepted['prompt'], preprocessing=accepted['preprocessing'], processor_implementation=accepted['processor_implementation'],
        precision=accepted['precision'], generation=accepted['generation'],
        parsing='same qwen_rec_io.decode_single_box; model_input_pixels using native processed image width/height; '
                'mapped to original image; multiple boxes invalid; no GT selection',
        execution='one HF model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timed and saved; '
                  'same in-memory model reused for fixed FLIR/test index0 GMAC profile',
        timing_boundary='original RGB image load, accepted native slow AutoProcessor chat template/image preprocessing, '
                        'BF16 SDPA generation, response decode and REC parse; CUDA synchronized; metric and writes excluded',
        warmup_count=WARMUPS, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose RGB filename is absent from complete FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution ops only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotation_sha256={'train': sha256(train_path), 'test': sha256(test_path)}))

    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler()
    runtime = None
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = Runtime('cuda:0')
        torch.cuda.synchronize(0)
        parameter_count = sum(parameter.numel() for parameter in runtime.model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.model), model_load_count=1,
                            loading_info=runtime.loading, parameter_count=parameter_count,
                            parameter_count_b=parameter_count / 1e9,
                            parameter_dtypes={str(dtype): sum(p.numel() for p in runtime.model.parameters() if p.dtype == dtype)
                                              for dtype in {p.dtype for p in runtime.model.parameters()}},
                            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
        torch.cuda.reset_peak_memory_stats(0)

        stage = 'warmup'
        sampler.set_phase(stage)
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                runtime.request(record, index, split='train')
                stream.write(json.dumps(dict(index=index, filename=str(record[0]), phase='warmup')) + '\n')
                stream.flush()
                if done == WARMUPS:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUPS}', flush=True)

        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        stage = 'measure'
        sampler.set_phase(stage)
        measured, started = [], time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == len(selected):
                    os.fsync(stream.fileno())
                    n = len(measured)
                    print(f'rgbtvg_flir/test {done}/{len(selected)} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/n:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/n:.2f} '
                          f'invalid={sum(item["pred_xyxy"] is None for item in measured)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        wall = time.perf_counter() - started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(sample, allow_nan=False) + '\n' for sample in sampler.samples)
            stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**runtime_info, model_request_count=runtime.request_count,
                       wall_seconds=wall, complete_formal_result=(not args.smoke_only and len(measured) == REQUESTS),
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(0),
                                                reserved_bytes=torch.cuda.max_memory_reserved(0)), nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        sampler = NvmlSampler(); sampler_closed = False
        sampler.start(); sampler.set_phase('profile')
        profiled = runtime.request(record, index, profile=True)
        sampler.stop(); profile_nvml = sampler.summary()
        with (output / 'profile_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(sample, allow_nan=False) + '\n' for sample in sampler.samples)
            stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed = True
        profile = dict(**profiled, **runtime_info, model_request_count=runtime.request_count,
                       model_reused=True, model_reloaded=False, extra_warmup=False,
                       fixed_sample=PROFILE_SAMPLE, nvml=profile_nvml,
                       prediction_equal={key: profiled.get(key) == measured[0].get(key)
                                         for key in ('response', 'response_token_ids', 'pred_xyxy', 'prompt')})
        profile_summary = single_sample_summary([profile]); profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        if args.smoke_only:
            checks = []
            for row in measured:
                saved = history[row['index']]
                comparable = ['response', 'pred_xyxy']
                if 'response_token_ids' in saved:
                    comparable.append('response_token_ids')
                checks.append(all(row.get(key) == saved.get(key) for key in comparable))
            if not all(checks):
                raise RuntimeError('Qwen2.5-VL smoke outputs differ from accepted RGB predictions')
            if not profile_summary['successfully_traced'] or nvml['sampling_errors'] or profile_nvml['sampling_errors']:
                raise RuntimeError('Qwen2.5-VL smoke profile or NVML sampling failed')
            if not all(profile['prediction_equal'].values()):
                raise RuntimeError('Profiled fixed sample differs from timed RGB request')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, timed_requests=len(measured), warmup_requests=len(warmup),
                model_load_count=1, same_model_instance=True, matches_accepted_rgb=checks,
                profile_success=profile_summary['successfully_traced'], gmacs=profile.get('gmacs')))
            print('Qwen2.5-VL GPU smoke passed: 20 warmups, 2 test requests, accepted RGB outputs match, '
                  'same-model fixed-sample profile', flush=True)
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
