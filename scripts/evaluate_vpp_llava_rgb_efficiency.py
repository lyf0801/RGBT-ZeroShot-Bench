#!/usr/bin/env python3
"""Measure the accepted VPP-LLaVA-13B RGB REC path on FLIR/test."""
import argparse
import copy
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/VPP-LLaVA'),
                str(ROOT / '.venvs/vpp_llava/lib/python3.10/site-packages')]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/vpp-llava-13b'
SOURCE = ROOT / 'vendor/VPP-LLaVA'
VENDOR = ROOT / 'vendor/VPP-LLaVA'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
REVISION = '2567a1dcd34350706cfe7102b56b6925f13ef8f4'
PROMPT = ('Please provide the bounding box coordinate of the region this sentence describes: '
          '{expression}. Each image is accompanied by axes. If the question pertains to the '
          'bounding box coordinates, refer to the axes for the response.')
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(jsonable(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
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


def decode_boxes(text, width, height):
    try:
        coords = [float(value) for value in text.strip('[]').split(', ')]
    except ValueError:
        return None, 'official_parser_failed'
    if len(coords) != 4 or not all(torch.isfinite(torch.tensor(value)) for value in coords):
        return None, 'nonfinite_or_wrong_length'
    box = torch.tensor(coords, dtype=torch.float32)
    side = max(width, height)
    box *= side
    if height > width:
        box[0::2] -= (height - width) // 2
        box = torch.nn.functional.relu(box)
    elif height < width:
        box[1::2] -= (width - height) // 2
        box = torch.nn.functional.relu(box)
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, 'degenerate_box'
    return box.tolist(), None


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
    warmup = [(index, row) for index, row in enumerate(train)
              if str(row[0]) not in test_images][:WARMUPS]
    if len(warmup) != WARMUPS:
        raise ValueError(f'Could not select {WARMUPS} image-disjoint train warmups')
    for _, row in warmup + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty referring expression')
    return train_path, test_path, warmup, list(enumerate(test))


class Runtime:
    def __init__(self):
        os.chdir(SOURCE)
        os.environ['EXTRA_VISION_TOWER_DELAY_LOAD'] = 'False'
        from transformers import AutoTokenizer
        from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
        from llava.utils import disable_torch_init
        disable_torch_init()
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL), use_fast=False, local_files_only=True)
        self.model, self.loading = LlavaLlamaForCausalLM.from_pretrained(
            str(MODEL), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            local_files_only=True, output_loading_info=True, device_map={'': 'cuda:0'})
        if any(self.loading.get(key) for key in
               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError(f'VPP-LLaVA checkpoint loading mismatch: {self.loading}')
        self.model.eval().to(device='cuda:0', dtype=torch.bfloat16)
        if len(self.tokenizer) != self.model.get_input_embeddings().num_embeddings:
            raise RuntimeError('VPP-LLaVA tokenizer/model embedding size mismatch')
        self.image_processor = self.model.get_vision_tower().image_processor
        self.extra_processor = self.model.get_extra_vision_tower().image_processor
        from llava.constants import (IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN,
                                     DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN)
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token
        from llava.eval.refcoco_all.model_refcoco_loader import process_images
        self.image_token_index = IMAGE_TOKEN_INDEX
        self.default_image_token = DEFAULT_IMAGE_TOKEN
        self.default_im_start_token = DEFAULT_IM_START_TOKEN
        self.default_im_end_token = DEFAULT_IM_END_TOKEN
        self.conversation = conv_templates['vicuna_v1']
        self.tokenizer_image_token = tokenizer_image_token
        self.process_images = process_images
        self.count = 0

    def request(self, record, index, timed=False, profile=False):
        path = image_path(record[0])
        with Image.open(path) as image_source:
            image = image_source.convert('RGB')
        width, height = image.size
        question = PROMPT.format(expression=str(record[3]))
        marker = self.default_image_token
        if self.model.config.mm_use_im_start_end:
            marker = self.default_im_start_token + marker + self.default_im_end_token
        conversation = self.conversation.copy()
        conversation.append_message(conversation.roles[0], marker + '\n' + question)
        conversation.append_message(conversation.roles[1], None)
        prompt = conversation.get_prompt()
        input_ids = self.tokenizer_image_token(
            prompt, self.tokenizer, self.image_token_index, return_tensors='pt').unsqueeze(0).to('cuda:0')
        pixels = self.process_images([image], self.image_processor, self.model.config).to(
            device='cuda:0', dtype=torch.bfloat16)
        extra = self.extra_processor.preprocess(copy.deepcopy(image), target={})
        extra_image = extra['image'].unsqueeze(0).to(device='cuda:0', dtype=torch.bfloat16)
        extra_mask = extra['mask'].unsqueeze(0).to(device='cuda:0')
        started = time.perf_counter_ns() if timed else None

        def infer():
            output = self.model.generate_custom(
                input_ids, images=pixels, image_sizes=[image.size], do_sample=False,
                temperature=0, top_p=None, num_beams=1, max_new_tokens=128, use_cache=True,
                extra_image=extra_image, extra_mask=extra_mask)
            response = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
            pred, error = decode_boxes(response, width, height)
            return output, response, pred, error

        if profile:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    with_flops=True, record_shapes=False, profile_memory=False) as trace:
                output, response, pred, error = infer()
                torch.cuda.synchronize()
            compute = profile_ops(trace)
        else:
            output, response, pred, error = infer()
            torch.cuda.synchronize()
            compute = {}
        self.count += 1
        gt = gt_box(record)
        row = dict(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
                   input_phrase=str(record[3]), width=width, height=height,
                   clip_shape=list(pixels.shape), detr_shape=list(extra_image.shape), prompt=prompt,
                   response=response, response_token_ids=output[0].cpu().tolist(), pred_xyxy=pred,
                   parse_error=error, gt_xyxy=gt,
                   iou=box_iou_float32(pred, gt) if pred is not None else 0.0, **compute)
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
    print(f'Preflight: VPP-LLaVA-13B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; '
          'official CLIP-square+DETR640/BF16/greedy128; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/vpp_llava').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh child under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    accepted_path = ROOT / 'configs/efficiency/vpp_llava.json'
    accepted = json.loads(accepted_path.read_text())
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text())
    if accepted.get('checkpoint_integrity') != integrity or accepted.get('revision') != REVISION:
        raise ValueError('VPP-LLaVA checkpoint differs from accepted RGB protocol')
    source_revision = accepted['source_commit']
    if source_revision != 'facddebf24064de927eaef7409c28a5ba1f3cb21':
        raise ValueError('VPP-LLaVA official source revision changed')
    deps = {
        'axis_initializer': sha(SOURCE / 'llava/prompt_utils/aux_imgs/image_axis.pt'),
        'detr_initializer': sha(ROOT / 'checkpoints/vpp-llava-deps/detr-r101-dc5-a2e86def.pth'),
        'clip_initializer': accepted['dependency_sha256']['clip_initializer'],
    }
    if deps != accepted['dependency_sha256']:
        raise ValueError('VPP-LLaVA auxiliary initializer integrity mismatch')
    atomic_json(output / 'protocol.json', dict(
        method='VPP-LLaVA-13B accepted RGB efficiency', modality='RGB',
        accepted_rgb_protocol_sha256=sha(accepted_path), revision=REVISION,
        checkpoint_integrity=integrity, source_revision=source_revision,
        dependency_sha256=deps, prompt=PROMPT,
        preprocessing='official CLIP mean square padding + CLIP336; official DETR long-side640 centered normalization/padding',
        generation={'do_sample': False, 'use_cache': True, 'max_new_tokens': 128,
                    'temperature': 0, 'top_p': None, 'num_beams': 1,
                    'dtype': 'bfloat16', 'attention': 'Transformers default'},
        parsing='official normalized xyxy split parser; square padding inverse and lower-bound relu; no GT selection',
        execution='one model load; 20 disjoint train warmups; full FLIR/test; fixed test index0 GMAC',
        warmup_count=WARMUPS, test_count=REQUESTS,
        gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={'train': sha(train_path), 'test': sha(test_path)}))
    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler()
    closed = False
    try:
        sampler.start()
        runtime = Runtime()
        params = sum(parameter.numel() for parameter in runtime.model.parameters())
        atomic_json(output / 'runtime.json', jsonable(dict(
            model_load_count=1, model_request_count=0, parameter_count=params,
            parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0),
            gpu_uuid=sampler.uuid, loading=runtime.loading)))
        sampler.set_phase('warmup')
        with (output / 'warmup.jsonl').open('x') as stream:
            for index, record in warmup:
                runtime.request(record, index)
                stream.write(json.dumps({'index': index, 'filename': str(record[0]),
                                         'phase': 'warmup'}) + '\n')
        sampler.set_phase('measured')
        rows = []
        started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == len(selected):
                    print(f'FLIR/test {done}/{len(selected)} '
                          f'Acc50={100*sum(r["iou"]>=.5 for r in rows)/done:.2f} '
                          f'Acc70={100*sum(r["iou"]>=.7 for r in rows)/done:.2f} '
                          f'invalid={sum(r["pred_xyxy"] is None for r in rows)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop()
        nvml = sampler.summary()
        sampler.close()
        closed = True
        summary = timing_summary(rows)
        summary.update(model_load_count=1, model_request_count=runtime.count,
                       timed_request_count=len(rows), warmup_request_count=len(warmup),
                       parameter_count=params, parameter_count_b=params / 1e9,
                       complete_formal_result=(not args.smoke_only and len(rows) == REQUESTS),
                       pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0),
                                            'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)
        sampler = NvmlSampler()
        sampler.start()
        sampler.set_phase('profile')
        validate_profile_sample({'index': 0, 'split': 'test', 'filename': str(test[0][1][0]),
                                 'caption': str(test[0][1][3])})
        profile_row = runtime.request(test[0][1], 0, profile=True)
        sampler.stop()
        profile_row['nvml'] = sampler.summary()
        sampler.close()
        closed = True
        profile_row.update(model_reused=True, model_reloaded=False, extra_warmup=False,
                           fixed_sample=PROFILE_SAMPLE)
        profile_summary = single_sample_summary([profile_row])
        profile_summary.update(profile_row)
        atomic_json(output / 'profile_summary.json', jsonable(profile_summary))
        atomic_json(output / 'runtime.json', jsonable(dict(
            model_load_count=1, model_request_count=runtime.count,
            parameter_count=params, parameter_count_b=params / 1e9,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
            loading=runtime.loading)))
        if args.smoke_only:
            same = all(profile_row.get(key) == rows[0].get(key)
                       for key in ('response', 'pred_xyxy', 'prompt'))
            if not profile_summary['successfully_traced'] or not same:
                raise RuntimeError('VPP-LLaVA smoke profile/output check failed')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, timed_requests=len(rows),
                warmup_requests=len(warmup), model_load_count=1,
                same_model_instance=True, profile_matches_timed_sample=same,
                gmacs=profile_row.get('gmacs')))
            print('VPP-LLaVA GPU smoke passed', flush=True)
    finally:
        if not closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
