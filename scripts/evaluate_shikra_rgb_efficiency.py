#!/usr/bin/env python3
"""Measure Shikra-7B RGB efficiency with the accepted native REC path."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'vendor/Shikra'), str(ROOT), str(ROOT / 'scripts')]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, timing_summary, atomic_json
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/shikra-7b'
CLIP = ROOT / 'checkpoints/clip-vit-large-patch14'
HISTORY = ROOT / 'runs/custom_official_rgb/shikra/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
SOURCE_COMMIT = 'ff79a4ced85d21739e1a4c5cec9e1e8f896b962c'
DELTA_REVISION = '3f9519647a3ce92099a201741a9a63e0e9b9b4cf'
PROMPT = 'Can you point out {expression} in the image <image> and provide the coordinates of its location?'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


def image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file(): return path
    if path.is_symlink():
        target = os.readlink(path); prefix = '../../'
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file(): return relocated
    raise FileNotFoundError(path)


def decode_box(answer, width, height, formatter):
    groups = formatter.extract(answer)
    if len(groups) != 1 or len(groups[0]) != 1: return None, 'missing_or_multiple_boxes'
    coords = groups[0][0]
    if len(coords) != 4 or not all(math.isfinite(x) for x in coords): return None, 'malformed_box'
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1): return None, 'out_of_range_or_degenerate_box'
    side = max(width, height); px1, py1, px2, py2 = x1 * side, y1 * side, x2 * side, y2 * side
    if width > height: py1 -= (width - height) // 2; py2 -= (width - height) // 2
    elif height > width: px1 -= (height - width) // 2; px2 -= (height - width) // 2
    box = [max(0., min(float(width), px1)), max(0., min(float(height), py1)), max(0., min(float(width), px2)), max(0., min(float(height), py2))]
    return (box, None) if box[0] < box[2] and box[1] < box[3] else (None, 'box_outside_original_image')


def profile_ops(trace):
    counted, other, omitted = Counter(), Counter(), Counter()
    for event in trace.key_averages():
        flops = int(getattr(event, 'flops', 0) or 0)
        if flops and event.key in MAC_OPERATORS: counted[event.key] += flops
        elif flops: other[event.key] += flops
        else: omitted[event.key] += int(event.count)
    macs = sum(counted.values()) / 2
    return dict(status='partial' if macs else 'no_supported_mac_estimate', gmacs=macs / 1e9 if macs else None, gflops=2 * macs / 1e9 if macs else None, counted_mac_operators=sorted(MAC_OPERATORS), profiler_flops_by_operator=dict(counted), profiler_non_mac_flops_by_operator=dict(other), profiler_ops_without_flop_estimate=dict(omitted))


def load_plan():
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train'); test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False); test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS: raise ValueError(f'Expected {REQUESTS} FLIR/test records, found {len(test)}')
    names = {str(row[0]) for row in test}; warm = [(i, row) for i, row in enumerate(train) if str(row[0]) not in names][:WARMUPS]
    for _, row in warm + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip(): raise ValueError('Empty FLIR expression')
    return train_path, test_path, warm, list(enumerate(test))


class Runtime:
    def __init__(self, device):
        from mmengine import Config
        from mllm.dataset.process_function import PlainBoxFormatter
        from mllm.models.builder.build_shikra import load_pretrained_shikra
        from mllm.models.shikra.shikra import ShikraConfig
        # Shikra's checkpoint config names the original HF repo.  In the
        # offline benchmark environment the pinned local CLIP must be bound
        # before ShikraLlamaModel is instantiated; overriding it afterward is
        # too late because the vision tower is loaded in __init__.
        model_config = ShikraConfig.from_pretrained(str(MODEL), local_files_only=True)
        model_config.mm_vision_tower = str(CLIP)
        args = Config(dict(type='shikra', version='v1', cache_dir=None, model_name_or_path=str(MODEL), vision_tower=str(CLIP), pretrain_mm_mlp_adapter=None, mm_vision_select_layer=-2, model_max_length=2048, freeze_backbone=False, tune_mm_mlp_adapter=False, freeze_mm_mlp_adapter=False, is_multimodal=True, sep_image_conv_front=False, image_token_len=256, mm_use_im_start_end=True, target_processor=dict(boxes=dict(type='PlainBoxFormatter')), process_func_args=dict(conv=dict(type='ShikraConvProcess'), target=dict(type='BoxFormatProcess'), text=dict(type='ShikraTextProcess'), image=dict(type='ShikraImageProcessor')), conv_args=dict(conv_template='vicuna_v1.1', transforms=dict(type='Expand2square'), tokenize_kwargs=dict(truncation_size=None)), gen_kwargs_set_pad_token_id=True, gen_kwargs_set_bos_token_id=True, gen_kwargs_set_eos_token_id=True))
        training = Config(dict(bf16=False, fp16=True, device=device, fsdp=None))
        self.model, self.preprocessor = load_pretrained_shikra(
            args, training, config=model_config, torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        self.model.to(dtype=torch.float16, device=device).eval(); self.model.model.vision_tower[0].to(dtype=torch.float16, device=device)
        self.preprocessor['target'] = {'boxes': PlainBoxFormatter()}; self.formatter = PlainBoxFormatter(); self.device = device; self.request_count = 0; self.args = args

    @torch.inference_mode()
    def request(self, record, index, timed=False, profile=False):
        from mllm.dataset.builder import prepare_interactive
        from mllm.dataset.utils.transform import expand2square
        filename, _, _, expression = record[:4]; path = image_path(filename)
        with Image.open(path) as source: image = source.convert('RGB')
        width, height = image.size; phrase = ' '.join(str(expression).split()); square = expand2square(image)
        ds = prepare_interactive(self.args, self.preprocessor); ds.set_image(square); task = PROMPT.format(expression=phrase); ds.append_message(role=ds.roles[0], message=task); inputs = ds.to_model_input()
        inputs['images'] = inputs['images'].to(device=self.device, dtype=torch.float16); inputs['input_ids'] = inputs['input_ids'].to(self.device)
        started = time.perf_counter_ns() if timed else None
        def infer():
            output = self.model.generate(**inputs, use_cache=True, do_sample=False, pad_token_id=self.preprocessor['text'].pad_token_id, bos_token_id=self.preprocessor['text'].bos_token_id, eos_token_id=self.preprocessor['text'].eos_token_id, max_new_tokens=1024, num_beams=1)
            answer = self.preprocessor['text'].batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
            return answer, decode_box(answer, width, height, self.formatter)
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], with_flops=True, record_shapes=False, profile_memory=False) as trace:
                answer, parsed = infer(); torch.cuda.synchronize(self.device)
            computed = profile_ops(trace)
        else: answer, parsed = infer(); torch.cuda.synchronize(self.device); computed = {}
        elapsed = (time.perf_counter_ns() - started) / 1e9 if timed else None; pred, error = parsed; gt = gt_box(record); iou = float(box_iou_float32(pred, gt)) if pred else 0.; self.request_count += 1
        row = dict(index=index, split='test', filename=str(filename), caption=str(expression), input_phrase=phrase, width=width, height=height, prompt=task, response=answer, pred_xyxy=pred, parse_error=error, gt_xyxy=gt, iou=iou, **computed)
        if timed: row['request_seconds'] = elapsed
        return row


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); p.add_argument('--smoke-only', action='store_true'); p.add_argument('--check-only', action='store_true'); a = p.parse_args()
    train_path, test_path, warm, test = load_plan(); commit = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/Shikra'), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != SOURCE_COMMIT: raise ValueError(f'Unexpected Shikra source commit: {commit}')
    print(f'Preflight: Shikra-7B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; official FP16/Expand2square/greedy1024; fixed GMAC sample=test index0', flush=True)
    if a.check_only: return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1: raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    out = a.output.resolve(); allowed = (ROOT / 'runs/efficiency_rgb/shikra').resolve()
    if out == allowed or not out.is_relative_to(allowed): raise ValueError(f'Output must be a fresh child under {allowed}')
    out.mkdir(parents=True, exist_ok=False); atomic_json(out / 'protocol.json', dict(method='Shikra-7B official RGB REC efficiency', source_commit=commit, delta_revision=DELTA_REVISION, prompt=PROMPT, preprocessing='official Shikra CLIP processor with white Expand2square', generation={'do_sample': False, 'max_new_tokens': 1024, 'num_beams': 1, 'use_cache': True}, precision='FP16', coordinate_system='normalized 0..1 square-canvas coordinates inverse-mapped to original pixels', execution='one native Shikra model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timed; same instance index0 GMAC profile', warmup_count=WARMUPS, test_count=REQUESTS, gmac_policy='fixed test index0; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs', annotations={'train': sha256(train_path), 'test': sha256(test_path)}, environment={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'Pillow')}))
    selected = test[:2] if a.smoke_only else test; sampler = NvmlSampler(); runtime = None; closed = False
    try:
        sampler.start(); runtime = Runtime('cuda:0'); params = sum(x.numel() for x in runtime.model.parameters()); info = dict(model_load_count=1, model_request_count=0, parameter_count=params, parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid); atomic_json(out / 'runtime.json', info)
        sampler.set_phase('warmup');
        with (out / 'warmup.jsonl').open('x') as stream:
            for index, record in warm: runtime.request(record, index); stream.write(json.dumps({'index': index, 'filename': str(record[0]), 'phase': 'warmup'}) + '\n')
        sampler.set_phase('measure'); measured = []; started = time.perf_counter()
        with (out / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True); measured.append(row); stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                if done % 20 == 0 or done == len(selected): print(f'FLIR/test {done}/{len(selected)} Acc50={100*sum(x["iou"]>=.5 for x in measured)/done:.2f} Acc70={100*sum(x["iou"]>=.7 for x in measured)/done:.2f} invalid={sum(x["pred_xyxy"] is None for x in measured)} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop(); nv = sampler.summary(); sampler.close(); closed = True; info['model_request_count'] = runtime.request_count; summary = timing_summary(measured); summary.update(info, complete_formal_result=(not a.smoke_only and len(measured) == REQUESTS), pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0), 'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nv); atomic_json(out / 'measure_summary.json', summary)
        sampler = NvmlSampler(); sampler.start(); sampler.set_phase('profile'); validate_profile_sample(dict(index=0, split='test', filename=str(test[0][1][0]), caption=str(test[0][1][3]))); profile = runtime.request(test[0][1], 0, profile=True); sampler.stop(); pnv = sampler.summary(); sampler.close(); closed = True; profile.update(info, model_reused=True, model_reloaded=False, extra_warmup=False, fixed_sample=PROFILE_SAMPLE, nvml=pnv, prediction_equal={k: profile.get(k) == measured[0].get(k) for k in ('response', 'pred_xyxy', 'prompt')}); ps = single_sample_summary([profile]); ps.update(profile); atomic_json(out / 'profile_summary.json', ps)
        if a.smoke_only:
            if not all(profile['prediction_equal'].values()) or not ps['successfully_traced']: raise RuntimeError('Shikra smoke mismatch or profile failure')
            atomic_json(out / 'smoke_summary.json', dict(passed=True, diagnostic_only=True, timed_requests=len(measured), warmup_requests=len(warm), model_load_count=1, same_model_instance=True, gmacs=profile.get('gmacs'))); print('Shikra GPU smoke passed: accepted RGB outputs and fixed-sample profile verified', flush=True)
    finally:
        if not closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__': main()
