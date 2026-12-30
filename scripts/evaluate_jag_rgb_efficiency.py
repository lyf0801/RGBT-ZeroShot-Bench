#!/usr/bin/env python3
"""Measure Jag RGB FLIR/test efficiency through its native single-request API."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'vendor/Jag')]

import torch
from jag.predict import GroundingPredictor
from rgb_efficiency_single_sample import MAC_OPERATORS, PROFILE_SAMPLE, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

ACCEPTED = ROOT / 'configs/efficiency/jag.json'
ANNOTATIONS = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG/ref_data_shuffled/rgbtvg_flir'
IMAGE_ROOT = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG/image_data/rgbtvg/rgbtvg-images/all/rgb'
CHECKPOINT = ROOT / 'checkpoints/jag'
WARMUP_COUNT = 20
TEST_COUNT = 2104


def resolve_rgb(filename):
    """Resolve RGB files relative to the dataset root after relocation."""
    path = IMAGE_ROOT / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        old_prefix = '../../'
        if target.startswith(old_prefix):
            relocated = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1]))) / target[len(old_prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate_protocol():
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != accepted['checkpoint_integrity']:
        raise RuntimeError('Jag checkpoint integrity manifest differs from the accepted RGB run')
    source_hashes = {}
    for path in sorted((ROOT / 'vendor/Jag/jag').glob('*.py')):
        source_hashes[str(path.relative_to(ROOT / 'vendor/Jag'))] = sha256(path)
    if source_hashes != accepted['official_source_sha256']:
        raise RuntimeError('Jag vendor source differs from the accepted RGB evaluation source')
    expected_versions = accepted['versions']
    actual_versions = {name: importlib.metadata.version(name) for name in expected_versions}
    if actual_versions != expected_versions:
        raise RuntimeError(f'Jag runtime versions differ from accepted RGB environment: {actual_versions}')
    return accepted, integrity, source_hashes, actual_versions


def load_records(accepted):
    train_path = ANNOTATIONS / 'rgbtvg_flir_train.pth'
    test_path = ANNOTATIONS / 'rgbtvg_flir_test.pth'
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        expected = accepted['annotations']['rgbtvg_flir'][split]
        if digest != expected:
            raise RuntimeError(f'FLIR/{split} annotation hash differs from accepted RGB protocol')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != TEST_COUNT:
        raise RuntimeError(f'Expected {TEST_COUNT} FLIR/test expressions, got {len(test)}')
    test_names = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train)
              if str(row[0]) not in test_names][:WARMUP_COUNT]
    if len(warmup) != WARMUP_COUNT:
        raise RuntimeError(f'Expected {WARMUP_COUNT} image-disjoint FLIR/train warmups')
    for index, row in warmup + list(enumerate(test)):
        if not isinstance(row[3], str) or not row[3].strip():
            raise ValueError(f'Empty expression at record {index}')
        resolve_rgb(row[0])
    profile = test[0]
    if str(profile[0]) != PROFILE_SAMPLE['filename'] or str(profile[3]) != PROFILE_SAMPLE['caption']:
        raise RuntimeError('FLIR/test index 0 differs from the fixed profiling request')
    return warmup, list(enumerate(test)), hashes


def gt_xyxy(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def request(runtime, index, record, timed=False):
    image_path = resolve_rgb(record[0])
    started = time.perf_counter_ns() if timed else None
    try:
        result = runtime.predict(image_path, str(record[3]))
        if timed:
            torch.cuda.synchronize()
        pred = result['bbox_xyxy']
        gt = gt_xyxy(record)
        score = box_iou_float32(pred, gt)
        row = dict(index=index, filename=str(record[0]), caption=str(record[3]),
                   input_phrase=str(record[3]).strip(), width=result['image_size'][0],
                   height=result['image_size'][1], pred_xyxy=pred, gt_xyxy=gt, iou=score,
                   raw_bbox_cxcywh_normalized=result['raw_bbox_cxcywh_normalized'],
                   bbox_xyxy_normalized=result['bbox_xyxy_normalized'],
                   coordinate_space=result['coordinate_space'], invalid=False)
    except ValueError as error:
        if not timed:
            raise
        torch.cuda.synchronize()
        row = dict(index=index, filename=str(record[0]), caption=str(record[3]),
                   input_phrase=str(record[3]).strip(), gt_xyxy=gt_xyxy(record),
                   pred_xyxy=None, iou=0.0, invalid=True,
                   error=f'{type(error).__name__}: {error}')
    if timed:
        row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite a nonempty efficiency run: {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)

    accepted, integrity, source_hashes, versions = load_and_validate_protocol()
    warmup, test, annotation_hashes = load_records(accepted)
    if args.check_only:
        print(f'Preflight: Jag RGB FLIR/test={TEST_COUNT}; image-disjoint train warmup={WARMUP_COUNT}; batch=1; fixed GMAC sample=test index0', flush=True)
        return
    protocol = dict(
        model='Jag / xyzzzh/Jag', modality='RGB', dataset='rgbtvg_flir', split='test',
        records=TEST_COUNT, warmup_requests=WARMUP_COUNT, warmup_split='train',
        warmup_image_overlap_with_test=0, batch_size=1, concurrency=1,
        execution='one native model load; image-disjoint train warmup; full test timing; same process fixed-request GMAC profile',
        source_protocol='accepted Jag RGB single-modal protocol; original RGB image, native processor/prompt/decode',
        checkpoint_integrity=integrity, source_sha256=source_hashes,
        annotation_sha256=annotation_hashes, versions=versions,
        precision=accepted['precision'], attention=accepted['attention'],
        prompt=accepted['prompt'], preprocessing=accepted['preprocessing'],
        max_pixels=accepted['max_pixels'], max_length=accepted['max_length'],
        decoding=accepted['decoding'],
        gmac_policy='fixed FLIR/test index 0 only; profiler-supported operations; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs')
    atomic_json(args.output / 'protocol.json', protocol)

    sampler = NvmlSampler(logical_index=0)
    sampler.start()
    runtime = None
    try:
        sampler.set_phase('model_load')
        load_started = time.perf_counter()
        runtime = GroundingPredictor.from_checkpoint(
            CHECKPOINT, device='cuda:0', weight_dtype='fp32',
            max_pixels=accepted['max_pixels'], max_length=accepted['max_length'])
        torch.cuda.synchronize()
        model_load_seconds = time.perf_counter() - load_started
        parameters = sum(parameter.numel() for parameter in runtime.model.parameters())
        atomic_json(args.output / 'model_runtime.json', dict(
            parameter_count=parameters, weight_dtype='FP32',
            inference_autocast='CUDA BF16', attention=accepted['attention'],
            processor_size=vars(runtime.processor.image_processor.size),
            model_load_seconds=model_load_seconds, device=str(runtime.device)))

        sampler.set_phase('warmup')
        with (args.output / 'warmup.jsonl').open('w', encoding='utf-8') as stream:
            for number, (index, record) in enumerate(warmup, 1):
                row = request(runtime, index, record)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if number % WARMUP_COUNT == 0:
                    os.fsync(stream.fileno())
                    print(f'FLIR/train warmup {number}/{WARMUP_COUNT}', flush=True)

        sampler.set_phase('measure')
        torch.cuda.reset_peak_memory_stats()
        measured = []
        wall_started = time.perf_counter()
        with (args.output / 'measure_requests.jsonl').open('w', encoding='utf-8') as stream:
            for number, (index, record) in enumerate(test, 1):
                row = request(runtime, index, record, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if number % 20 == 0 or number == TEST_COUNT:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/test {number}/{TEST_COUNT} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/number:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/number:.2f} '
                          f'invalid={sum(item["invalid"] for item in measured)} '
                          f'elapsed={time.perf_counter()-wall_started:.1f}s', flush=True)
        torch.cuda.synchronize()
        wall_seconds = time.perf_counter() - wall_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        timing = timing_summary(measured)
        atomic_json(args.output / 'measure_summary.json', dict(
            protocol='Jag native RGB; FLIR/test; batch=1; one pass',
            test_records=TEST_COUNT, warmup_records=WARMUP_COUNT,
            model_load_seconds=model_load_seconds, wall_seconds=wall_seconds,
            request_timing=timing, pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            pytorch_peak_reserved_bytes=torch.cuda.max_memory_reserved(), nvml=nvml,
            parameter_count=parameters, complete=len(measured) == TEST_COUNT))

        profile_index, profile_record = test[0]
        sampler.set_phase('gmac_profile')
        profiled_request = None
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA], with_flops=True) as profiler:
            profiled_request = request(runtime, profile_index, profile_record)
            torch.cuda.synchronize()
        averages = profiler.key_averages()
        events = [event for event in averages if event.key in MAC_OPERATORS and event.flops]
        total_flops = sum(int(event.flops) for event in events)
        profile = dict(index=profile_index, filename=profile_record[0],
                       caption=str(profile_record[3]), split='test',
                       status='partial' if total_flops > 0 else 'unavailable',
                       gmacs=total_flops / 2e9 if total_flops > 0 else None,
                       profiler_flops=total_flops if total_flops > 0 else None,
                       counted_mac_operators=[dict(operator=event.key, flops=int(event.flops))
                                              for event in events],
                       profiler_ops_without_flop_estimate={e.key: e.count for e in averages if not e.flops},
                       profiler_non_mac_flops_by_operator={e.key: int(e.flops) for e in averages
                                                           if e.flops and e.key not in MAC_OPERATORS},
                       counting='1 MAC=2 FLOPs; GMACs=profiler FLOPs/2e9',
                       coverage='PARTIAL; only operations supported by torch.profiler are counted',
                       request=profiled_request, model_reused=True, model_reloaded=False,
                       extra_warmup=False)
        profile.update(single_sample_summary([profile]))
        atomic_json(args.output / 'profile_summary.json', profile)
        sampler.set_phase('complete')
        print(f'Completed Jag RGB efficiency run: {args.output}', flush=True)
    finally:
        try:
            sampler.stop()
        finally:
            try:
                sampler.close()
            except Exception:
                pass


if __name__ == '__main__':
    main()
