#!/usr/bin/env python3
"""Measure one accepted ChatRex RGB session on FLIR/test."""

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import torch
from PIL import Image

import evaluate_chatrex as baseline
from chatrex_protocol import build_prompt
from chatrex_runtime import ChatRexRuntime
from rec_offline_alignment_policy import FIRST_SELECTED_POLICY, first_selected_box, raw_selected_indices
from rexseek_resume import append_row, read_rows
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_compat import verify_sources
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
MODEL = ROOT / 'checkpoints/chatrex-7b'
UPN = ROOT / 'checkpoints/upn-large/upn_large.pth'
ACCEPTED = ROOT / 'runs/custom_official_rgb/chatrex/full'
ALIGNED = ROOT / 'runs/custom_official_rgb/chatrex/full_aligned'
DATASET = 'rgbtvg_flir'
EXPECTED_TEST_SHA256 = '739f1354a44210c39583460f076612e3bbbc6afd3e6a05777c5e80505d15e2d0'
EXPECTED_TRAIN_SHA256 = 'a1be052b46361c2aab255923715e4c211b3452298d71e82f30ea2b0d50ff3882'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
PACKAGES = ('torch', 'torchvision', 'transformers', 'timm', 'mmengine', 'open-clip-torch')
CURRENT_SELECTION_POLICY = FIRST_SELECTED_POLICY


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def versions(expected):
    loaded = {name: importlib.metadata.version(name) for name in PACKAGES}
    mismatch = {name: (expected[name], actual) for name, actual in loaded.items()
                if actual != expected[name]}
    if mismatch:
        raise RuntimeError(f'Loaded dependency versions differ from the accepted RGB run: {mismatch}')
    import transformers
    import torchvision
    import timm
    import mmengine
    import open_clip
    import torch
    return dict(versions=loaded, python=sys.version, executable=sys.executable,
                host=platform.node(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), torch_file=torch.__file__,
                transformers_file=transformers.__file__, torchvision_file=torchvision.__file__,
                timm_file=timm.__file__, mmengine_file=mmengine.__file__,
                open_clip_file=open_clip.__file__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                torch_threads=torch.get_num_threads(),
                omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                seeds='accepted ChatRex RGB seed 20; set once before loading; no per-row reseed')


def input_path(image_root, filename, allow_diagnostic):
    path = image_root / filename
    if allow_diagnostic and not path.is_file() and path.is_symlink():
        target = path.resolve()
        old_home = Path('../..')
        if target.is_relative_to(old_home):
            relocated = ROOT.parents[1] / target.relative_to(old_home)
            if relocated.is_file():
                return relocated
    return path


def scoring_run(protocol, protocol_path):
    # Original runs used a separate offline alignment pass. A release run
    # already stores the first-tag box in full. Never fall back from a
    # missing or damaged alignment of a legacy run to its old union boxes.
    if not ALIGNED.exists() and not ALIGNED.is_symlink():
        sources = protocol['source_sha256']
        if (protocol.get('parsing') != 'first literal object index in complete objects regions, invalid first selection is a miss'
                or any(sources[name] != sha256(ROOT / name)
                       for name in ('scripts/chatrex_protocol.py', 'scripts/evaluate_chatrex.py'))):
            raise ValueError('Original ChatRex RGB runs also require full_aligned')
        return ACCEPTED
    aligned = json.loads((ALIGNED / 'protocol.json').read_text())
    if (aligned.get('source_protocol') != protocol
            or aligned.get('output_correction') != CURRENT_SELECTION_POLICY
            or aligned.get('source_sha256', {}).get('protocol.json') != sha256(protocol_path)
            or aligned.get('implementation_sha256', {}).get('scripts/rec_offline_alignment_policy.py')
            != sha256(ROOT / 'scripts/rec_offline_alignment_policy.py')):
        raise ValueError('Current ChatRex single-box scoring policy differs from full_aligned provenance')
    return ALIGNED


def protocol_and_workload(allow_diagnostic):
    protocol_path = ACCEPTED / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    if protocol.get('rgb_only') is not True or protocol.get('record_limit') is not None:
        raise ValueError('ChatRex full RGB protocol is not the accepted unlimited RGB run')
    if protocol.get('checkpoint_integrity') != json.loads((MODEL / 'integrity_verified.json').read_text()):
        raise ValueError('ChatRex checkpoint metadata differs from accepted RGB protocol')
    checkpoint_files = set(json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map'].values())
    if not checkpoint_files.issubset(protocol['checkpoint_integrity']['sha256']):
        raise ValueError('Accepted RGB protocol does not cover all ChatRex model shards')
    upn_provenance = json.loads((ROOT / 'checkpoints/upn-large/provenance.json').read_text())
    if upn_provenance != protocol['upn_provenance'] or sha256(UPN) != upn_provenance['sha256']:
        raise ValueError('UPN-Large checkpoint differs from the accepted RGB run')

    core_sources = ('scripts/evaluate_chatrex.py', 'scripts/chatrex_protocol.py',
                    'scripts/chatrex_runtime.py', 'scripts/rexseek_resume.py',
                    'vendor/ChatRex/tests/test_chatrex_detection.py',
                    'vendor/ChatRex/chatrex/upn/inference_wrapper.py',
                    'vendor/ChatRex/chatrex/upn/configs/upn_large.py',
                    'vendor/ChatRex/chatrex/upn/ops/src/cuda/ms_deform_attn_cuda.cu',
                    'vendor/ChatRex/chatrex/tools/visualize.py')
    verify_sources(protocol['source_sha256'], required=core_sources)
    if protocol['prompt'] != build_prompt('{expression}'):
        raise ValueError('ChatRex RGB prompt differs from the timing prompt')
    scoring = scoring_run(protocol, protocol_path)

    from datasets.rgbt_grounding import split_path
    annotation_paths = {
        'train': split_path(DATA / 'ref_data_shuffled', DATASET, 'train'),
        'test': split_path(DATA / 'ref_data_shuffled', DATASET, 'test'),
    }
    expected = {'train': EXPECTED_TRAIN_SHA256, 'test': EXPECTED_TEST_SHA256}
    records = {}
    for split, path in annotation_paths.items():
        digest = sha256(path)
        if digest != expected[split] or protocol['annotations'][DATASET][split] != digest:
            raise ValueError(f'FLIR/{split} annotation differs from accepted RGB workload')
        records[split] = torch.load(path, map_location='cpu', weights_only=False)
    if len(records['test']) != 2104:
        raise ValueError(f'Expected 2,104 FLIR/test records; found {len(records["test"])}')
    test_names = {str(row[0]) for row in records['test']}
    warmup = [(i, row) for i, row in enumerate(records['train'])
              if str(row[0]) not in test_names][:20]
    if len(warmup) != 20:
        raise ValueError('Could not select 20 FLIR/train requests disjoint from all test images')
    image_root = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
    for split, selected in (('train', [row for _, row in warmup]),
                            ('test', records['test'])):
        for index, row in enumerate(selected):
            if not str(row[3]).strip() or not input_path(image_root, row[0], allow_diagnostic).is_file():
                raise ValueError(f'Missing RGB image or empty expression in FLIR/{split}:{index}')
    aligned_rows = read_rows(scoring / DATASET / 'test_predictions.jsonl')
    if len(aligned_rows) != len(records['test']):
        raise ValueError(f'Expected 2,104 aligned RGB records; found {len(aligned_rows)}')
    for i, (record, row) in enumerate(zip(records['test'], aligned_rows)):
        if (row.get('index') != i or row.get('filename') != record[0]
                or row.get('caption') != str(record[3])):
            raise ValueError(f'ChatRex FLIR/test identity mismatch at row {i}')
        selected = first_selected_box(raw_selected_indices(row['response']), row['candidate_boxes'])
        if row['pred_xyxy'] != selected:
            raise ValueError(f'ChatRex FLIR/test selection mismatch at row {i}')
    return protocol_path, protocol, scoring, records, warmup, aligned_rows, image_root


def image_read(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def invoke(runtime, identity, image, source_path):
    result = runtime(image, identity['filename'], identity['caption'], source_path)
    indices = raw_selected_indices(result['response'])
    prediction = first_selected_box(indices, result['candidate_boxes'])
    return dict(response=result['response'], prompt=build_prompt(identity['caption']),
                input_phrase=identity['caption'], input_shapes=result['input_shapes'],
                candidate_boxes=result['candidate_boxes'],
                candidate_scores=result['candidate_scores'], selected_indices=indices,
                pred_xyxy=prediction, skip_reason=result['skip_reason'],
                proposal_cache_hit=runtime.last_proposal_cache_hit)


def set_cache_stage(runtime, cache_root, stage):
    stage_root = cache_root / stage
    stage_root.mkdir(parents=True, exist_ok=False)
    runtime.output = stage_root
    runtime.last_proposal_cache_hit = False
    if not hasattr(runtime, '_efficiency_native_proposals'):
        runtime._efficiency_native_proposals = runtime.proposals
    original = runtime._efficiency_native_proposals
    stats = Counter()

    def counted(image, filename, source_path):
        key = hashlib.sha256(filename.encode()).hexdigest()
        cached = (runtime.output / 'proposal_cache' / f'{key}.json').is_file()
        stats['cache_hits' if cached else 'cache_misses'] += 1
        runtime.last_proposal_cache_hit = cached
        return original(image, filename, source_path)

    runtime.proposals = counted
    return stats


def count_parameters(runtime):
    unique = {}
    for component in (runtime.upn.model, runtime.model):
        for parameter in component.parameters():
            unique[id(parameter)] = parameter
    by_dtype = Counter()
    for parameter in unique.values():
        by_dtype[str(parameter.dtype)] += parameter.numel()
    total = sum(p.numel() for p in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(by_dtype),
                components=dict(upn=sum(p.numel() for p in runtime.upn.model.parameters()),
                                chatrex=sum(p.numel() for p in runtime.model.parameters())),
                scope='UPN-Large + ChatRex-7B; shared Parameter objects counted once')


def profile_request(runtime, identity, image, source_path):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=False,
                                profile_memory=False, with_flops=True) as profiler:
        output = invoke(runtime, identity, image, source_path)
        torch.cuda.synchronize()
    counted, other_flops, uncounted = {}, {}, {}
    for event in profiler.key_averages():
        if event.flops and event.key in MAC_OPERATORS:
            counted[event.key] = int(event.flops)
        elif event.flops:
            other_flops[event.key] = int(event.flops)
        else:
            uncounted[event.key] = int(event.count)
    gflops = sum(counted.values()) / 1e9
    return dict(**output, status='partial', gflops=gflops, gmacs=gflops / 2,
                profiler_flops_by_operator=counted,
                profiler_non_mac_flops_by_operator=other_flops,
                profiler_ops_without_flop_estimate=uncounted,
                coverage='PARTIAL; PyTorch-recognized matrix/convolution operations only; custom ops and omitted attention work may be absent')


def profile_summary(rows, planned, cache_stats, identity):
    if planned != PROFILE_REQUESTS:
        raise ValueError('Only the fixed FLIR/test index0 request is profiled')
    return dict(**identity, **single_sample_summary(rows), proposal_cache=dict(cache_stats))


def write_nvml(path, samples, phase):
    with Path(path).open('x', encoding='utf-8') as stream:
        for row in samples:
            if row['phase'] == phase:
                append_row(stream, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    expected_protocol_path, accepted, scoring, records, warmup, history, image_root = protocol_and_workload(diagnostic)
    runtime_versions = accepted['runtime_versions']
    loaded_environment = versions(runtime_versions)
    allowed = ROOT / ('runs/efficiency_diagnostics/chatrex' if diagnostic
                      else 'runs/efficiency_rgb/chatrex')
    output = args.output.resolve()
    if not output.is_relative_to(allowed.resolve()) or output == allowed.resolve():
        raise ValueError(f'Output must be under a unique directory below {allowed}')
    print(f'Preflight: ChatRex RGB FLIR/test=2104, train warmup=20, batch=1; '
          f'runtime versions={runtime_versions}; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES for this single-card run')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('0', ''):
        raise ValueError('Efficiency timing must not use CUDA_LAUNCH_BLOCKING diagnostics')
    if output.exists():
        raise FileExistsError(f'Use a fresh efficiency run directory: {output}')
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    measure_cache_root = output / 'measure_cache'
    profile_cache_root = output / 'profile_cache'
    measure_cache_root.mkdir()
    profile_cache_root.mkdir()
    count = args.diagnostic_limit or 2104
    source_files = [
        Path(__file__), ROOT / 'scripts/chatrex_rgb_efficiency_bootstrap.py',
        ROOT / 'scripts/chatrex_protocol.py', ROOT / 'scripts/chatrex_runtime.py',
        ROOT / 'scripts/score_selected_region.py',
        ROOT / 'scripts/evaluate_chatrex.py', ROOT / 'scripts/rec_offline_alignment_policy.py',
        ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
        ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py',
        ROOT / 'scripts/custom_tasks/chatrex_rgb_efficiency.sh',
    ]
    atomic_json(output / 'protocol.json', dict(
        method='UPN-Large + ChatRex-7B', modality='RGB',
        accepted_rgb_protocol_sha256=sha256(expected_protocol_path),
        scoring_run=scoring.name, aligned_scoring_protocol_sha256=sha256(scoring / 'protocol.json'),
        aligned_selection_policy=CURRENT_SELECTION_POLICY,
        sources_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        annotation_sha256={'train': EXPECTED_TRAIN_SHA256, 'test': EXPECTED_TEST_SHA256},
        runtime_versions=runtime_versions, loaded_environment=loaded_environment,
        warmup_requests=20, formal_requests=2104, diagnostic_only=diagnostic,
        diagnostic_limit=args.diagnostic_limit, batch_size=1, concurrency=1, repetitions=1,
        warmup_policy='first20 FLIR/train requests whose image filenames are absent from all FLIR/test images',
        inference='existing ChatRexRuntime: FP32 ChatRex weights with BF16 autocast; FP32 UPN; original UPN fine_grained_prompt, min_score=.3, NMS=.8; original ChatRex processor and greedy512',
        proposal_cache='original per-image, text-independent cache semantics; separate initially empty cache for measure and profile, so UPN is run once per unique test image in each pass',
        execution='one process and model load each for UPN/ChatRex; warmup once; save full timing before profiling fixed FLIR/test index0 using same instances',
        nvml_target_interval_ms=10, nvml_sampler='same-process thread; actual sample gaps recorded',
        timing='decode original RGB to CPU PIL before timer; include UPN cache lookup/inference, ChatRex generate, current raw-first selected-box parsing; synchronize CUDA; exclude IO, IoU and serialization',
        gmac_workload=PROFILE_POLICY,
        gmac_rule='PyTorch profiler recognized matrix/convolution ops; 1 GMAC = 1e9 MAC; 1 MAC = 2 FLOPs; partial coverage disclosed'))

    from verify_mllm_zero_shot import box_iou_float32
    sampler = NvmlSampler()
    phase = 'startup'
    runtime = None
    try:
        sampler.start()
        start = time.perf_counter()
        import random
        import numpy as np
        random.seed(20)
        np.random.seed(20)
        torch.manual_seed(20)
        torch.cuda.manual_seed_all(20)
        runtime = ChatRexRuntime(MODEL, measure_cache_root, 'cuda:0')
        native_metadata_path = measure_cache_root / 'model_runtime.json'
        native_metadata = json.loads(native_metadata_path.read_text())
        native_metadata['single_box_mapping'] = CURRENT_SELECTION_POLICY
        native_metadata['scoring_implementation'] = 'rec_offline_alignment_policy.py; native legacy union parser is not called'
        atomic_json(native_metadata_path, native_metadata)
        torch.cuda.synchronize()
        startup_seconds = time.perf_counter() - start
        runtime_info = dict(pid=os.getpid(), runtime_instance_id=id(runtime),
                            chatrex_model_instance_id=id(runtime.model),
                            upn_model_instance_id=id(runtime.upn.model),
                            chatrex_model_load_count=1, upn_model_load_count=1,
                            model_loads='one ChatRex-7B and one UPN-Large instance, both reused for all stages',
                            parameters=count_parameters(runtime), environment=loaded_environment,
                            startup_seconds=startup_seconds, precision=accepted['precision'],
                            generation=accepted['generation'])
        atomic_json(output / 'runtime.json', runtime_info)
        measure_cache_stats = set_cache_stage(runtime, measure_cache_root, 'measure')

        phase = 'warmup'
        sampler.set_phase('warmup')
        warmup_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                identity = dict(index=index, split='train', filename=str(record[0]),
                                caption=str(record[3]))
                image_path = input_path(image_root, record[0], diagnostic)
                image = image_read(image_path)
                row = invoke(runtime, identity, image, image_path)
                torch.cuda.synchronize()
                append_row(stream, dict(identity, **row))
                if done % 20 == 0:
                    print(f'warmup: {done}/20 elapsed={time.perf_counter()-warmup_started:.1f}s', flush=True)
        measurement_rows = []
        phase = 'measured'
        measure_cache_stats.clear()
        sampler.set_phase('measured')
        torch.cuda.reset_peak_memory_stats()
        stage_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for index, record in enumerate(records['test'][:count]):
                identity = dict(index=index, split='test', filename=str(record[0]),
                                caption=str(record[3]))
                image_path = input_path(image_root, record[0], diagnostic)
                image = image_read(image_path)
                torch.cuda.synchronize()
                request_started = time.perf_counter_ns()
                result = invoke(runtime, identity, image, image_path)
                torch.cuda.synchronize()
                seconds = (time.perf_counter_ns() - request_started) / 1e9
                gt = baseline.gt_box(record)
                iou = box_iou_float32(result['pred_xyxy'], gt) if result['pred_xyxy'] else 0.
                row = dict(identity, **result, gt_xyxy=gt, iou=iou, request_seconds=seconds,
                           parse_status='valid_first_selected_box' if result['pred_xyxy'] else 'invalid_first_selected_box')
                append_row(stream, row)
                measurement_rows.append(row)
                if (index + 1) % 20 == 0 or index + 1 == count:
                    print(f'measure: {index+1}/{count} elapsed={time.perf_counter()-stage_started:.1f}s', flush=True)
        torch.cuda.synchronize()
        sampler.set_phase('measure_finished')
        sampler.stop()
        timing = timing_summary(measurement_rows)
        timed_parameters = dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                               reserved_bytes=torch.cuda.max_memory_reserved())
        measurement_identity = dict(pid=os.getpid(), runtime_instance_id=id(runtime),
                                    chatrex_model_instance_id=id(runtime.model),
                                    upn_model_instance_id=id(runtime.upn.model),
                                    model_load_count=1, chatrex_model_load_count=1,
                                    upn_model_load_count=1, warmup_reused=True, warmup_requests=20)
        timing.update(**measurement_identity, diagnostic_only=diagnostic,
                      complete_formal_result=not diagnostic and len(measurement_rows) == 2104,
                      pytorch_peak_memory=timed_parameters, nvml=sampler.summary(),
                      proposal_cache=dict(measure_cache_stats),
                      stage_wall_seconds=time.perf_counter()-stage_started,
                      historical_box_comparison=dict(
                          compared=len(measurement_rows),
                          differing_indices=[i for i, (row, old) in enumerate(zip(measurement_rows, history))
                                             if row['pred_xyxy'] != old.get('pred_xyxy')],
                          policy='first-selected aligned RGB output used for comparison only; never replace measured output'))
        atomic_json(output / 'measure_summary.json', timing)
        write_nvml(output / 'measure_nvml_samples.jsonl', sampler.samples, 'measured')
        print(f'Saved timing/VRAM before profiler: {output / "measure_summary.json"}', flush=True)

        profile_cache_stats = set_cache_stage(runtime, profile_cache_root, 'profile')
        profile_rows = []
        phase = 'profile'
        torch.cuda.reset_peak_memory_stats()
        profile_started = time.perf_counter()
        with (output / 'profile_requests.jsonl').open('x', encoding='utf-8') as stream:
            for index, record in enumerate(records['test'][:PROFILE_REQUESTS]):
                identity = dict(index=index, split='test', filename=str(record[0]),
                                caption=str(record[3]))
                image_path = input_path(image_root, record[0], diagnostic)
                image = image_read(image_path)
                try:
                    validate_profile_sample(identity)
                    row = profile_request(runtime, identity, image, image_path)
                    gt = baseline.gt_box(record)
                    row.update(gt_xyxy=gt, iou=box_iou_float32(row['pred_xyxy'], gt) if row['pred_xyxy'] else 0.)
                    if any(row[key] != measurement_rows[index][key]
                           for key in ('response', 'candidate_boxes', 'selected_indices', 'pred_xyxy')):
                        row['measure_profile_prediction_mismatch'] = True
                    else:
                        row['measure_profile_prediction_mismatch'] = False
                except Exception as error:
                    row = dict(identity, status='trace_failed', error=repr(error),
                               traceback=traceback.format_exc())
                row.update(identity)
                append_row(stream, row)
                profile_rows.append(row)
                if (index + 1) % 20 == 0 or index + 1 == PROFILE_REQUESTS:
                    print(f'profile: {index+1}/{PROFILE_REQUESTS} elapsed={time.perf_counter()-profile_started:.1f}s', flush=True)
        torch.cuda.synchronize()
        profile_result = profile_summary(profile_rows, PROFILE_REQUESTS, profile_cache_stats, measurement_identity)
        profile_result.update(diagnostic_only=diagnostic,
                              complete_formal_result=not diagnostic and
                              profile_result['complete_workload'] and len(profile_rows) == PROFILE_REQUESTS,
                              pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                                                       reserved_bytes=torch.cuda.max_memory_reserved()),
                              stage_wall_seconds=time.perf_counter()-profile_started,
                              memory_scope='timed pass only; see measure_summary.json')
        if sampler.errors:
            profile_result['complete_formal_result'] = False
        atomic_json(output / 'profile_summary.json', profile_result)
        print(json.dumps(profile_result, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        atomic_json(output / f'{phase}_failure.json',
                    dict(error=repr(error), traceback=traceback.format_exc(),
                         complete_formal_result=False))
        raise
    finally:
        sampler.stop()
        sampler.close()


if __name__ == '__main__':
    main()
