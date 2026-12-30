#!/usr/bin/env python3
"""Measure the accepted VLM-R1-REC-3B RGB REC path on FLIR/test."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/vlmr1-rec-3b'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
REVISION = 'b9a4c5aa915faddc7e129c3f61d630ceef73a911'
PROMPT = ('Please provide the bounding box coordinate of the region this sentence describes: '
          '{expression}. First output the thinking process in <think> </think> tags and then '
          'output the final answer in <answer> </answer> tags. Output the final answer in JSON format.')
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        module = __import__(name.replace('-', '_'))
        return getattr(module, '__version__', 'unknown')


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(jsonable(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, 'item'):
        try:
            return value.item()
        except Exception:
            pass
    return value


def image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        if target.startswith('../../'):
            relocated = ROOT.parents[1] / target[len('../../'):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


def decode_boxes(text, width, height, input_width, input_height):
    answer = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    box = (re.search(r'\{.*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)]\s*.*\}',
                     answer.group(1), re.DOTALL) if answer else None)
    if box is None:
        return None, 'no_official_answer_box'
    x1, y1, x2, y2 = map(int, box.groups())
    if x2 <= x1 or y2 <= y1:
        return None, 'nonpositive_box'
    return [x1 * width / input_width, y1 * height / input_height,
            x2 * width / input_width, y2 * height / input_height], None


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


def load_plan():
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, found {len(test)}')
    test_images = {str(row[0]) for row in test}
    warmup = [(i, row) for i, row in enumerate(train)
              if str(row[0]) not in test_images][:WARMUPS]
    if len(warmup) != WARMUPS:
        raise ValueError(f'Could not select {WARMUPS} image-disjoint warmups')
    for _, row in warmup + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty referring expression')
    return train_path, test_path, warmup, list(enumerate(test))


class Runtime:
    def __init__(self, device):
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.device = torch.device(device)
        self.process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True, use_fast=False)
        loaded = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(MODEL), torch_dtype=torch.bfloat16, device_map={'': device},
            local_files_only=True, output_loading_info=True, attn_implementation='sdpa')
        self.model, self.loading = loaded
        bad = {k: self.loading.get(k) for k in
               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
               if self.loading.get(k)}
        if bad:
            raise RuntimeError(f'VLM-R1 checkpoint loading mismatch: {bad}')
        self.model.eval()
        self.count = 0

    def request(self, record, index, timed=False, profile=False):
        path = image_path(record[0])
        with Image.open(path) as image:
            width, height = image.size
        phrase = str(record[3])
        prompt = PROMPT.format(expression=phrase)
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': str(path)}, {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, padding_side='left', return_tensors='pt').to(self.device)
        input_height = int(inputs['image_grid_thw'][0, 1]) * self.processor.image_processor.patch_size
        input_width = int(inputs['image_grid_thw'][0, 2]) * self.processor.image_processor.patch_size
        started = time.perf_counter_ns() if timed else None

        def infer():
            output = self.model.generate(**inputs, use_cache=True, do_sample=False, max_new_tokens=256)
            generated = output[:, inputs.input_ids.shape[1]:]
            response = self.processor.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            pred, error = decode_boxes(response, width, height, input_width, input_height)
            return output, response, pred, error

        if profile:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    with_flops=True, record_shapes=False, profile_memory=False) as trace:
                output, response, pred, error = infer()
                torch.cuda.synchronize(self.device)
            comp = profile_ops(trace)
        else:
            output, response, pred, error = infer()
            torch.cuda.synchronize(self.device)
            comp = {}
        self.count += 1
        gt = gt_box(record)
        row = dict(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
                   input_phrase=str(record[3]), width=width, height=height,
                   input_width=input_width, input_height=input_height, prompt=prompt,
                   response=response, response_token_ids=output[0].cpu().tolist(),
                   pred_xyxy=pred, parse_error=error, gt_xyxy=gt,
                   iou=box_iou_float32(pred, gt) if pred is not None else 0.0, **comp)
        if timed:
            row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
        return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    train_path, test_path, warmup, test = load_plan()
    print(f'Preflight: VLM-R1-REC-3B RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUPS}; official Qwen2.5-VL dynamic/SDPA/BF16/greedy256; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/vlmr1').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh child under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text())
    atomic_json(output / 'protocol.json', dict(
        method='VLM-R1-REC-3B official RGB efficiency', modality='RGB', revision=REVISION,
        prompt=PROMPT, preprocessing='official Qwen2VLImageProcessor use_fast=False; dynamic resolution',
        generation={'do_sample': False, 'use_cache': True, 'max_new_tokens': 256,
                    'dtype': 'bfloat16', 'attention': 'sdpa'},
        parsing='official answer-tag integer JSON box; inverse image_grid_thw patch mapping; no clipping',
        execution='one model; 20 disjoint train warmups; full FLIR/test; fixed test index0 GMAC',
        warmup_count=WARMUPS, test_count=REQUESTS,
        gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={'train': sha(train_path), 'test': sha(test_path)},
        checkpoint_sha256=sha(MODEL / 'integrity_verified.json'),
        environment={n: package_version(n) for n in ('torch', 'transformers', 'qwen-vl-utils', 'accelerate')}))
    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler(); closed = False
    try:
        sampler.start(); runtime = Runtime('cuda:0')
        params = sum(p.numel() for p in runtime.model.parameters())
        atomic_json(output / 'runtime.json', jsonable(dict(
            model_load_count=1, model_request_count=0, parameter_count=params,
            parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0),
            gpu_uuid=sampler.uuid, loading=runtime.loading)))
        sampler.set_phase('warmup')
        with (output / 'warmup.jsonl').open('x') as stream:
            for index, record in warmup:
                runtime.request(record, index)
                stream.write(json.dumps({'index': index, 'filename': str(record[0]), 'phase': 'warmup'}) + '\n')
        sampler.set_phase('measured'); rows = []; started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True); rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                if done % 20 == 0 or done == len(selected):
                    print(f'FLIR/test {done}/{len(selected)} '
                          f'Acc50={100*sum(r["iou"]>=.5 for r in rows)/done:.2f} '
                          f'Acc70={100*sum(r["iou"]>=.7 for r in rows)/done:.2f} '
                          f'invalid={sum(r["pred_xyxy"] is None for r in rows)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop(); nvml = sampler.summary(); sampler.close(); closed = True
        summary = timing_summary(rows)
        summary.update(model_load_count=1, model_request_count=runtime.count,
                       parameter_count=params, parameter_count_b=params / 1e9,
                       complete_formal_result=(not args.smoke_only and len(rows) == REQUESTS),
                       pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0),
                                            'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)
        sampler = NvmlSampler(); sampler.start(); sampler.set_phase('profile')
        validate_profile_sample({'index': 0, 'split': 'test', 'filename': str(test[0][1][0]),
                                 'caption': str(test[0][1][3])})
        profile_row = runtime.request(test[0][1], 0, profile=True)
        sampler.stop(); profile_row['nvml'] = sampler.summary(); sampler.close(); closed = True
        profile_row.update(model_reused=True, model_reloaded=False, extra_warmup=False,
                           fixed_sample=PROFILE_SAMPLE)
        profile_summary = single_sample_summary([profile_row]); profile_summary.update(profile_row)
        atomic_json(output / 'profile_summary.json', jsonable(profile_summary))
        if args.smoke_only:
            if not profile_summary['successfully_traced']:
                raise RuntimeError('VLM-R1 smoke profile failed')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, timed_requests=len(rows),
                warmup_requests=len(warmup), model_load_count=1,
                same_model_instance=True, gmacs=profile_row.get('gmacs')))
            print('VLM-R1 GPU smoke passed', flush=True)
    finally:
        if not closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__':
    main()
