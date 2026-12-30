#!/usr/bin/env python3
"""GroundAnything RGB efficiency measurement through its native DLM service."""
import argparse, hashlib, json, os, time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
from evaluate_groundanything_official import (
    DATASETS, prepare_phrase, infer_one, tokenizer_contract, gt_box, sha256_file,
)
from rgb_efficiency_support import NvmlSampler, atomic_json
from rgb_efficiency_single_sample import PROFILE_SAMPLE

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANN = DATA / 'ref_data_shuffled/rgbtvg_flir'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
WARMUP = 20

def read_records():
    train = torch.load(ANN / 'rgbtvg_flir_train.pth', map_location='cpu', weights_only=False)
    test = torch.load(ANN / 'rgbtvg_flir_test.pth', map_location='cpu', weights_only=False)
    test_names = {str(row[0]) for row in test}
    warm = [(i, row) for i, row in enumerate(train) if str(row[0]) not in test_names][:WARMUP]
    if len(test) != 2104 or len(warm) != WARMUP:
        raise RuntimeError(f'Unexpected FLIR sizes: train warmup={len(warm)}, test={len(test)}')
    return warm, list(enumerate(test))

def request(base_url, model, row, contract, timeout, *, index):
    image = IMAGE_ROOT / str(row[0])
    if not image.is_file(): raise FileNotFoundError(image)
    with Image.open(image) as im: width, height = im.size
    phrase = prepare_phrase(str(row[3]))
    started = time.perf_counter()
    result = infer_one(base_url, model, image, phrase, contract, 512, timeout)
    elapsed = time.perf_counter() - started
    coords = result['pred_xyxy']
    pixel = None
    if coords:
        pixel = [coords[i] / 999 * max((width if i % 2 == 0 else height) - 1, 0) for i in range(4)]
    gt = gt_box(row)
    ix = iy = inter = union = 0.0
    if pixel:
        ix = max(0.0, min(pixel[2], gt[2]) - max(pixel[0], gt[0]))
        iy = max(0.0, min(pixel[3], gt[3]) - max(pixel[1], gt[1]))
        inter = ix * iy
        union = max(0.0, pixel[2]-pixel[0]) * max(0.0, pixel[3]-pixel[1]) + (gt[2]-gt[0]) * (gt[3]-gt[1]) - inter
    score = inter / union if union else 0.0
    return dict(index=index, filename=str(row[0]), caption=str(row[3]),
                input_phrase=phrase, width=width, height=height, gt_xyxy=gt, pred_xyxy=pixel,
                normalized_box=coords, raw_answer=result.get('raw_answer'), finish_reason=result.get('finish_reason'),
                parse_error=result.get('parse_error'), all_normalized_boxes=result.get('all_xyxy'), iou=score,
                request_seconds=elapsed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--model', default='groundinganything')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--tokenizer-json', type=Path, default=ROOT / 'checkpoints/groundanything/tokenizer.json')
    ap.add_argument('--timeout', type=float, default=600)
    args = ap.parse_args()
    # The launcher creates the run directory before starting the service/log
    # plumbing. Reusing that empty directory is safe; never overwrite a run
    # that already contains protocol, request, or summary files.
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f'Output exists and is not empty: {args.output}')
    warm, test = read_records()
    contract = tokenizer_contract(args.tokenizer_json)
    atomic_json(args.output / 'protocol.json', dict(
        method='GroundAnything', modality='RGB', dataset='rgbtvg_flir', split='test', records=2104,
        warmup_requests=20, batch_size=1, concurrency=1,
        native_service='official DLM/SGLang denoise service; one service/model load',
        prompt='official build_refer_bbox_prompt(prepare_phrase(expression))',
        generation='official temperature=0 top_p=1 max_tokens=512 ignore_eos stop=<|box_end|>',
        selection='first returned bbox; no GT selection or union',
        execution='load service once; warmup once; time full test; save; profile fixed request in same service',
        gmacs='N/A: HTTP/SGLang service exposes no model-forward FLOP counter; client timing is not GMACs',
        counting='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs; no fabricated estimate',
        annotation_sha256={'train': sha256_file(ANN / 'rgbtvg_flir_train.pth'), 'test': sha256_file(ANN / 'rgbtvg_flir_test.pth')},
        checkpoint= json.loads((ROOT / 'checkpoints/groundanything/integrity_verified.json').read_text()),
        source_sha256={str(p.relative_to(ROOT)): sha256_file(p) for p in [Path(__file__), ROOT/'scripts/evaluate_groundanything_official.py', ROOT/'scripts/custom_tasks/groundanything_rgb_efficiency.sh']}))
    sampler = NvmlSampler(); sampler.start();
    with (args.output / 'warmup.jsonl').open('w', encoding='utf8') as stream:
        for n, (index, row) in enumerate(warm, 1):
            result = request(args.base_url, args.model, row, contract, args.timeout, index=index)
            stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
            if n % 20 == 0: print(f'warmup {n}/{WARMUP}', flush=True)
    sampler.set_phase('measure'); torch.cuda.reset_peak_memory_stats(); measured=[]; begin=time.perf_counter()
    with (args.output / 'measure_requests.jsonl').open('w', encoding='utf8') as stream:
        for n, (index, row) in enumerate(test, 1):
            result = request(args.base_url, args.model, row, contract, args.timeout, index=index)
            measured.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
            if n % 20 == 0 or n == len(test): print(f'rgbtvg_flir/test {n}/{len(test)} elapsed={time.perf_counter()-begin:.1f}s', flush=True)
    sampler.set_phase('measure_finished'); sampler.stop(); nvml=sampler.summary(); sampler.close()
    total=sum(r['request_seconds'] for r in measured)
    atomic_json(args.output / 'measure_summary.json', dict(records=len(measured), batch_size=1, request_seconds=total,
        wall_seconds=time.perf_counter()-begin, fps=len(measured)/total if total else 0, throughput=len(measured)/total if total else 0,
        invalid=sum(r['pred_xyxy'] is None for r in measured), acc50=sum(r['iou'] >= .5 for r in measured)/len(measured),
        acc70=sum(r['iou'] >= .7 for r in measured)/len(measured), mean_iou=sum(r['iou'] for r in measured)/len(measured),
        pytorch_peak_allocated=torch.cuda.max_memory_allocated(), pytorch_peak_reserved=torch.cuda.max_memory_reserved(), nvml=nvml))
    # One same-service fixed request after timing is saved. FLOPs are deliberately N/A.
    index, row = test[0]
    profile = request(args.base_url, args.model, row, contract, args.timeout, index=index)
    atomic_json(args.output / 'profile_summary.json', dict(sample=PROFILE_SAMPLE, status='unavailable', gmacs=None, gflops=None,
        reason='GroundAnything uses an external SGLang service; the OpenAI endpoint does not expose model forward FLOPs and profiling the client would count no model FLOPs',
        same_service=True, profile_request_seconds=profile['request_seconds']))
    print(f'Completed: {args.output}', flush=True)

if __name__ == '__main__': main()
