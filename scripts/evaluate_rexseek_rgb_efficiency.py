#!/usr/bin/env python3
"""Measure the official GroundingDINO Swin-T + RexSeek-3B RGB cascade."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from typing import Any, Union
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT.parents[1]
sys.path[:0] = [str(ROOT / 'vendor/GroundingDINO'), str(ROOT / 'vendor/RexSeek'), str(ROOT), str(ROOT / 'scripts')]
import numpy as np
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, timing_summary, atomic_json
from verify_mllm_zero_shot import box_iou_float32
from rexseek_protocol import parse_object_indices, indices_to_box
from rexseek_resume import read_rows

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
GDINO = ROOT / 'checkpoints/groundingdino-original-swint'
REXSEEK = ROOT / 'checkpoints/rexseek-3b'
GDINO_CONFIG = ROOT / 'vendor/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
TEXT_THRESHOLD = 0.25
BOX_THRESHOLD = 0.25
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = ROOT.parents[1] / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def gt_box(record):
    x, y, w, h = map(float, record[2])
    return [x, y, x + w, y + h]


def official_functions():
    source = ROOT / 'vendor/RexSeek/demos/rexseek_grounding_dino.py'
    tree = ast.parse(source.read_text())
    names = {'gdino_load_image', 'inference_gdino', 'inference_rexseek'}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    import groundingdino.datasets.transforms as T
    from groundingdino.util.inference import predict
    from rexseek.utils.inference_utils import prepare_input_for_rexseek
    # The official demo evaluates annotations such as ``Union[str, Image.Image]``
    # while defining its extracted functions.  Builtin ``object`` cannot be
    # subscripted, so inject the real typing objects here.
    namespace = dict(torch=torch, T=T, np=np, Image=Image, Any=Any, Union=Union,
                     predict=predict, prepare_input_for_rexseek=prepare_input_for_rexseek)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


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
    return dict(status='partial' if macs else 'no_supported_mac_estimate', gmacs=macs / 1e9 if macs else None,
                gflops=2 * macs / 1e9 if macs else None, counted_mac_operators=sorted(MAC_OPERATORS),
                profiler_flops_by_operator=dict(counted), profiler_non_mac_flops_by_operator=dict(other),
                profiler_ops_without_flop_estimate=dict(omitted))


def load_plan():
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, found {len(test)}')
    test_names = {str(row[0]) for row in test}
    warm = [(i, row) for i, row in enumerate(train) if str(row[0]) not in test_names][:WARMUPS]
    for _, row in warm + list(enumerate(test)):
        image_path(row[0])
        if not str(row[3]).strip():
            raise ValueError('Empty FLIR expression')
    return train_path, test_path, warm, list(enumerate(test))


class Runtime:
    def __init__(self, device):
        from groundingdino.models import build_model
        from groundingdino.util.slconfig import SLConfig
        from groundingdino.util.misc import clean_state_dict
        from rexseek.builder import load_rexseek_model
        from rexseek.model.architecture.rexseek import RexSeekQwenConfig
        from rexseek.utils.inference_utils import modify_processor_resolution
        cfg = SLConfig.fromfile(str(GDINO_CONFIG)); cfg.device = 'cuda'; cfg.text_encoder_type = str(ROOT / 'checkpoints/bert-base-uncased')
        self.detector = build_model(cfg)
        state = clean_state_dict(torch.load(GDINO / 'groundingdino_swint_ogc.pth', map_location='cpu', weights_only=False)['model'])
        loading = self.detector.load_state_dict(state, strict=False)
        if loading.missing_keys or set(loading.unexpected_keys) - {'label_enc.weight', 'bert.embeddings.position_ids'}:
            raise RuntimeError(f'GroundingDINO checkpoint loading failed: {loading}')
        self.detector.eval().cuda()
        config = RexSeekQwenConfig.from_pretrained(str(REXSEEK)); config.mm_vision_tower = str(ROOT / 'checkpoints/clip-vit-large-patch14-336')
        self.tokenizer, self.model, self.processor, _ = load_rexseek_model(str(REXSEEK), device='cuda:0', device_map='auto', config=config, delay_load=False)
        self.model.eval()
        self.processor, self.crop = modify_processor_resolution(self.processor)
        self.f = official_functions()
        self.device = torch.device(device); self.request_count = 0
        self.template = {'SYSTEM': '<|im_start|>system\n{system}<|im_end|>\n', 'INSTRUCTION': '<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n', 'SUFFIX': '<|im_end|>', 'SUFFIX_AS_EOS': True, 'SEP': '\n', 'STOP_WORDS': ['<|im_end|>', '<|endoftext|>']}

    @torch.inference_mode()
    def request(self, record, index, timed=False, profile=False):
        filename, _, _, expression = record[:4]; path = image_path(filename)
        with Image.open(path) as source:
            image = source.convert('RGB')
        phrase = str(expression).replace('\n', ' ').strip(); width, height = image.size
        def infer():
            boxes = self.f['inference_gdino'](image, [phrase], self.detector,
                                              TEXT_TRESHOLD=TEXT_THRESHOLD, BOX_TRESHOLD=BOX_THRESHOLD)
            if len(boxes) > 100:
                raise RuntimeError('Official RexSeek object-token vocabulary cannot represent >100 candidates')
            question = f'Please detect {phrase} in this image. Answer the question with object indexes.'
            response = ''
            if len(boxes):
                response = self.f['inference_rexseek'](image, self.processor, self.tokenizer, self.model,
                                                       self.crop, boxes, question)
            ids = parse_object_indices(response, len(boxes))
            pred = indices_to_box(ids, boxes.detach().cpu().tolist())
            return boxes.detach().cpu().tolist(), response, ids, pred
        started = time.perf_counter_ns() if timed else None
        if profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                        with_flops=True, record_shapes=False, profile_memory=False) as trace:
                boxes, response, ids, pred = infer(); torch.cuda.synchronize()
            computed = profile_ops(trace)
        else:
            boxes, response, ids, pred = infer(); torch.cuda.synchronize(); computed = {}
        elapsed = (time.perf_counter_ns() - started) / 1e9 if timed else None
        gt = gt_box(record); iou = float(box_iou_float32(pred, gt)) if pred else 0.0; self.request_count += 1
        row = dict(index=index, split='test', filename=str(filename), caption=str(expression), input_phrase=str(expression),
                   detector_prompt=phrase, rexseek_question=f'Please detect {phrase} in this image. Answer the question with object indexes.',
                   width=width, height=height, candidate_boxes=boxes, selected_indices=ids, response=response,
                   gt_xyxy=gt, pred_xyxy=pred, iou=iou, **computed)
        if timed: row['request_seconds'] = elapsed
        return row


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True); parser.add_argument('--smoke-only', action='store_true'); parser.add_argument('--check-only', action='store_true'); args = parser.parse_args()
    train_path, test_path, warm, test = load_plan()
    gdino_integrity = json.loads((GDINO / 'integrity_verified.json').read_text()); rex_integrity = json.loads((REXSEEK / 'integrity_verified.json').read_text())
    if sha(GDINO / 'groundingdino_swint_ogc.pth') != gdino_integrity['sha256']['groundingdino_swint_ogc.pth']:
        raise ValueError('GroundingDINO checkpoint SHA256 mismatch')
    print(f'Preflight: GroundingDINO Swin-T OGC + RexSeek-3B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; official 0.25/0.25, 336/768, FP32+FP16/BF16; fixed GMAC sample=test index0', flush=True)
    if args.check_only: return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1: raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    out = args.output.resolve(); allowed = (ROOT / 'runs/efficiency_rgb/rexseek').resolve()
    if out == allowed or not out.is_relative_to(allowed): raise ValueError(f'Output must be a fresh child under {allowed}')
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'protocol.json', dict(method='Original GroundingDINO Swin-T OGC + RexSeek-3B RGB efficiency', modality='RGB', task='official RexSeek cascade; full expression newline folded for both detector and referring question', detector_thresholds={'box': BOX_THRESHOLD, 'text': TEXT_THRESHOLD}, preprocessing='official GroundingDINO 800/1333; official RexSeek 336 CLIP + 768 auxiliary', generation={'do_sample': False, 'max_new_tokens': 512, 'temperature': 0.0, 'top_p': None}, selection='official object-index parser; native candidate order; union of selected proposals as existing aligned benchmark rule', precision='GroundingDINO FP32; RexSeek FP16 inputs with BF16 autocast', execution='one detector + one RexSeek model load; 20 disjoint FLIR/train warmups; full FLIR/test timed; same instances fixed test index0 GMAC profile', warmup_count=WARMUPS, test_count=REQUESTS, gmac_policy='fixed test index0; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs', annotations={'train': sha(train_path), 'test': sha(test_path)}, checkpoint_integrity={'gdino': gdino_integrity, 'rexseek': rex_integrity}, environment={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'numpy', 'Pillow', 'accelerate')}))
    selected = test[:2] if args.smoke_only else test; sampler = NvmlSampler(); runtime = None; closed = False
    try:
        sampler.start(); runtime = Runtime('cuda:0'); params = sum(p.numel() for p in runtime.detector.parameters()) + sum(p.numel() for p in runtime.model.parameters())
        info = dict(model_load_count=2, detector_model_load_count=1, rexseek_model_load_count=1, model_request_count=0, parameter_count=params, parameter_count_b=params / 1e9, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid); atomic_json(out / 'runtime.json', info)
        sampler.set_phase('warmup')
        with (out / 'warmup.jsonl').open('x') as stream:
            for index, record in warm: runtime.request(record, index); stream.write(json.dumps({'index': index, 'filename': str(record[0]), 'phase': 'warmup'}) + '\n')
        sampler.set_phase('measure'); measured = []; started = time.perf_counter()
        with (out / 'measure_requests.jsonl').open('x') as stream:
            for done, (index, record) in enumerate(selected, 1):
                row = runtime.request(record, index, timed=True); measured.append(row); stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
                if done % 20 == 0 or done == len(selected): print(f'FLIR/test {done}/{len(selected)} Acc50={100*sum(x["iou"]>=.5 for x in measured)/done:.2f} Acc70={100*sum(x["iou"]>=.7 for x in measured)/done:.2f} invalid={sum(x["pred_xyxy"] is None for x in measured)} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        sampler.stop(); nv = sampler.summary(); sampler.close(); closed = True; info['model_request_count'] = runtime.request_count
        summary = timing_summary(measured); summary.update(info, complete_formal_result=(not args.smoke_only and len(measured) == REQUESTS), pytorch_peak_memory={'allocated_bytes': torch.cuda.max_memory_allocated(0), 'reserved_bytes': torch.cuda.max_memory_reserved(0)}, nvml=nv); atomic_json(out / 'measure_summary.json', summary)
        sampler = NvmlSampler(); sampler.start(); sampler.set_phase('profile'); validate_profile_sample(dict(index=0, split='test', filename=str(test[0][1][0]), caption=str(test[0][1][3]))); profile = runtime.request(test[0][1], 0, profile=True); sampler.stop(); pnv = sampler.summary(); sampler.close(); closed = True
        profile.update(info, model_reused=True, model_reloaded=False, extra_warmup=False, fixed_sample=PROFILE_SAMPLE, nvml=pnv, prediction_equal={k: profile.get(k) == measured[0].get(k) for k in ('response', 'pred_xyxy', 'selected_indices')}); prof_summary = single_sample_summary([profile]); prof_summary.update(profile); atomic_json(out / 'profile_summary.json', prof_summary)
        if args.smoke_only:
            if not all(profile['prediction_equal'].values()) or not prof_summary['successfully_traced']: raise RuntimeError('RexSeek smoke mismatch or profile failure')
            atomic_json(out / 'smoke_summary.json', dict(passed=True, diagnostic_only=True, timed_requests=len(measured), warmup_requests=len(warm), model_load_count=2, same_model_instances=True, gmacs=profile.get('gmacs'))); print('RexSeek GPU smoke passed: official cascade and fixed-sample profile verified', flush=True)
    finally:
        if not closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__': main()
