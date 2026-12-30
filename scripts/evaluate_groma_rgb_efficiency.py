#!/usr/bin/env python3
"""Groma RGB efficiency pass using the retained native REC runtime."""
import argparse, json, os, sys, time, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/Groma'), str(ROOT / 'vendor/Groma/mmcv')]
import torch
from PIL import Image
from cogvlm_groma_runtime import Groma
from cogvlm_groma_evaluation import template_plan
from rgb_efficiency_support import NvmlSampler, atomic_json
from rgb_efficiency_single_sample import MAC_OPERATORS, PROFILE_SAMPLE

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANN = DATA / 'ref_data_shuffled/rgbtvg_flir'
IMAGES = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
WARMUP = 20

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def box(rec):
    x, y, w, h = map(float, rec[2]); return [x, y, x + w, y + h]

def iou(a, b):
    if a is None: return 0.0
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = max(0., a[2]-a[0]) * max(0., a[3]-a[1]) + max(0., b[2]-b[0]) * max(0., b[3]-b[1]) - inter
    return inter / area if area else 0.0

def load_records():
    train = torch.load(ANN / 'rgbtvg_flir_train.pth', map_location='cpu', weights_only=False)
    test = torch.load(ANN / 'rgbtvg_flir_test.pth', map_location='cpu', weights_only=False)
    names = {str(r[0]) for r in test}
    warm = [(i, r) for i, r in enumerate(train) if str(r[0]) not in names][:WARMUP]
    if len(warm) != WARMUP or len(test) != 2104: raise RuntimeError('Unexpected FLIR records')
    return warm, list(enumerate(test))

def path(name):
    p = IMAGES / str(name)
    if not p.is_file(): raise FileNotFoundError(p)
    return p


def template_indices(warm, total, match_rgb):
    train = template_plan(2026, 'rgbtvg_flir', 'train', max(i for i, _ in warm) + 1)
    test = template_plan(2026, 'rgbtvg_flir', 'test', total)
    if match_rgb:
        return [train[i] for i, _ in warm], test
    # The archived timer reset its RNG for every test request. Reproduce
    # that series explicitly, including its sequential warm-up choices.
    return train[:len(warm)], [test[0]] * total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--diagnostic-limit', type=int)
    ap.add_argument('--match-rgb-templates', action='store_true',
                    help='Use the formal RGB template per split index. The default reproduces historical timing.')
    args = ap.parse_args()
    if args.diagnostic_limit is not None and not 1 <= args.diagnostic_limit <= 2104:
        ap.error('--diagnostic-limit must be in [1, 2104]')
    args.output.mkdir(parents=True, exist_ok=False)
    warm, test = load_records(); count = args.diagnostic_limit or len(test)
    warm_ids, test_ids = template_indices(warm, len(test), args.match_rgb_templates)
    policy = 'formal RGB per-index' if args.match_rgb_templates else 'historical timing, fixed first test template'
    print(f'Groma template policy: {policy}', flush=True)
    torch.manual_seed(2026); torch.cuda.manual_seed_all(2026)
    sampler = NvmlSampler(); sampler.start()
    runtime = Groma('cuda:0')
    model = runtime.model
    params = {id(p): p for p in model.parameters()}
    atomic_json(args.output / 'protocol.json', dict(method='Groma-7B', modality='RGB', dataset='rgbtvg_flir', split='test',
        records=len(test), warmup=WARMUP, batch_size=1, template_policy=policy, seed=2026,
        diagnostic_limit=args.diagnostic_limit,
        execution='one model load; 20 train warmup; full test timing; same process fixed index-0 profile',
        gmac_policy='single fixed FLIR/test index 0; 1GMAC=1e9 MAC; 1MAC=2 FLOPs',
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), ROOT/'scripts/cogvlm_groma_runtime.py', ROOT/'scripts/cogvlm_groma_evaluation.py']}))
    def run_one(index, rec, template, timed=False):
        im = Image.open(path(rec[0])).convert('RGB')
        started = time.perf_counter_ns() if timed else None
        result = runtime(im, str(rec[3]), template)
        if timed: torch.cuda.synchronize()
        row = dict(index=index, filename=str(rec[0]), caption=str(rec[3]), gt_xyxy=box(rec), **result)
        row['iou'] = iou(row.get('pred_xyxy'), row['gt_xyxy'])
        if timed: row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
        return row
    with (args.output / 'warmup.jsonl').open('w') as f:
        for n, ((idx, rec), ti) in enumerate(zip(warm, warm_ids), 1):
            f.write(json.dumps(run_one(idx, rec, ti), ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
            if n % 20 == 0: print(f'warmup {n}/{WARMUP}', flush=True)
    sampler.set_phase('measure'); torch.cuda.reset_peak_memory_stats(); measured=[]; started=time.perf_counter()
    with (args.output / 'measure_requests.jsonl').open('w') as f:
        for n, (idx, rec) in enumerate(test[:count], 1):
            row = run_one(idx, rec, test_ids[idx], True); measured.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
            if n % 20 == 0 or n == count: print(f'rgbtvg_flir/test {n}/{count} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    sampler.set_phase('measure_finished'); sampler.stop(); nvml=sampler.summary(); sampler.close()
    summary=dict(requests=len(measured), warmup=WARMUP, elapsed_seconds=sum(r['request_seconds'] for r in measured),
        fps=len(measured)/sum(r['request_seconds'] for r in measured), throughput=len(measured)/sum(r['request_seconds'] for r in measured),
        invalid=sum(r['pred_xyxy'] is None for r in measured), pytorch_peak_allocated=torch.cuda.max_memory_allocated(),
        pytorch_peak_reserved=torch.cuda.max_memory_reserved(), nvml=nvml, parameters=sum(p.numel() for p in params.values()),
        complete=not args.diagnostic_limit or args.diagnostic_limit == 2104)
    atomic_json(args.output / 'measure_summary.json', summary)
    # Reuse loaded model; profile exactly the fixed request, after timing was persisted.
    identity, rec = test[0]
    ti = test_ids[identity]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], with_flops=True) as prof:
        profile = run_one(identity, rec, ti, False); torch.cuda.synchronize()
    events = prof.key_averages()
    counted = {e.key: int(e.flops) for e in events if e.key in MAC_OPERATORS and e.flops}
    flops = sum(counted.values())
    atomic_json(args.output / 'profile_summary.json', dict(sample=PROFILE_SAMPLE, status='partial', gmacs=flops/2e9, gflops=flops/1e9,
        request=profile, profiler_flops_by_operator=counted,
        profiler_ops_without_flop_estimate={e.key: e.count for e in events if not e.flops},
        profiler_non_mac_flops_by_operator={e.key: int(e.flops) for e in events if e.flops and e.key not in MAC_OPERATORS},
        counting='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs', parameters=sum(p.numel() for p in params.values())))
    print(f'Completed: {args.output}', flush=True)

if __name__ == '__main__': main()
