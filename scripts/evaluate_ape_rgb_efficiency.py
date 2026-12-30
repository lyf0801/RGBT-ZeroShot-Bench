#!/usr/bin/env python3
"""Isolated APE FP32 efficiency measurement; accepted accuracy files are read-only.

One model process loads and warms up once, saves normal measurements, then
profiles one fixed FLIR/test request with the same loaded model. Interrupted runs are not
resumed. --diagnostic-limit is explicitly NOT a formal efficiency result.
"""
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

from ape_rgb_efficiency_runtime import Runtime, expression
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT/'configs/efficiency/ape.json'
MAC_OPERATORS = frozenset(('conv', 'linear', 'addmm', 'bmm', 'matmul', 'mm', 'einsum'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def warmup_indices(train, test):
    """First twenty TRAIN requests, excluding every TEST image filename."""
    test_images = {str(row[0]) for row in test}
    indices = [i for i, row in enumerate(train) if str(row[0]) not in test_images][:20]
    if len(indices) != 20:
        raise ValueError('Fewer than 20 independent training requests')
    return indices


def identity(index, record, split):
    x, y, w, h = map(float, record[2])
    return dict(index=index, split=split, filename=str(record[0]),
                original_expression=str(record[3]), actual_expression=expression(record),
                gt_xyxy=[x, y, x+w, y+h])


def workload():
    import torch
    import evaluate_ape as baseline
    from datasets.rgbt_grounding import split_path
    paths = {split: split_path(baseline.DATA/'ref_data_shuffled', 'rgbtvg_flir', split)
             for split in ('train', 'test')}
    records = {split: torch.load(path, map_location='cpu', weights_only=False)
               for split, path in paths.items()}
    if len(records['test']) != 2104 or sha256(paths['test']) != (
            '739f1354a44210c39583460f076612e3bbbc6afd3e6a05777c5e80505d15e2d0'):
        raise ValueError('FLIR/test annotation differs from accepted workload')
    indices = warmup_indices(records['train'], records['test'])
    plan = dict(dataset='rgbtvg_flir', split='test', measured_requests=2104,
                formal_repetitions=1, batch_size=1, concurrent_requests=1,
                annotation_sha256={s: sha256(p) for s, p in paths.items()},
                warmup_policy='first20 FLIR/train requests without any FLIR/test image filename',
                warmup=[identity(i, records['train'][i], 'train') for i in indices],
                measured=[identity(i, rec, 'test') for i, rec in enumerate(records['test'])])
    # Resolve all paths before reserving the GPU. No historical prediction used
    # for selecting the workload, and no image resizing outside DefaultPredictor.
    for split, selected in (('train', indices), ('test', range(2104))):
        for i in selected:
            baseline.resolve_image(baseline.IMAGE_ROOT/records[split][i][0])
    return records, indices, plan, baseline


def parameter_counts(model):
    unique = {id(p): p for p in model.parameters()}
    dtypes = Counter()
    for parameter in unique.values():
        dtypes[str(parameter.dtype)] += parameter.numel()
    return dict(total_unique_parameters=sum(p.numel() for p in unique.values()),
                total_unique_parameters_b=sum(p.numel() for p in unique.values())/1e9,
                registered_requires_grad_parameters=sum(p.numel() for p in unique.values()
                                                        if p.requires_grad),
                parameters_by_dtype=dict(dtypes),
                scope='all loaded APE vision/language/projector parameters, shared Parameter objects counted once',
                active_parameters='not inferred from total resident parameter count')


def environment(torch):
    packages = {}
    for name in ('torch', 'torchvision', 'timm', 'transformers', 'fvcore', 'detectron2', 'numpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version, executable=sys.executable, host=platform.node(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), device_name=torch.cuda.get_device_name(0),
                packages=packages, torch_threads=torch.get_num_threads(),
                omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                cuda_launch_blocking=os.environ.get('CUDA_LAUNCH_BLOCKING'),
                seeds='unchanged accepted baseline: no additional seed',
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cpu_affinity=sorted(os.sched_getaffinity(0)))


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    stream.flush()


def profile_request(runtime, image, phrase):
    """Trace this full native request, not just its backbone or one module."""
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn.jit_handles import get_shape
    from math import prod
    torch = runtime.torch

    class NativeRequest(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Registration makes all native weights visible to the tracer.
            self.model = runtime.predictor.model

        def forward(self, unused):
            with torch.inference_mode():
                result = runtime.predictor(image, phrase)
            instances = result['instances']
            return instances.pred_boxes.tensor, instances.scores

    analysis = FlopCountAnalysis(NativeRequest(), (torch.zeros(1),))
    def matmul_macs(inputs, outputs):
        # fvcore's default assumes two matrices and raises on vector matmul.
        # Each output scalar sums A.shape[-1] products, including vector and
        # broadcasted matmul. This changes counting only, never native forward.
        left = get_shape(inputs[0])
        output = get_shape(outputs[0])
        if left is None or output is None:
            raise ValueError('Unknown matmul shape: cannot certify this count')
        return prod(output)*left[-1]
    analysis.set_op_handle('aten::matmul', matmul_macs)
    analysis.tracer_warnings('none').unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    operators = dict(analysis.by_operator())
    unsupported = dict(analysis.unsupported_ops())
    macs = sum(v for k, v in operators.items() if k in MAC_OPERATORS)
    # Non-MAC arithmetic is recorded separately, never mislabeled as GMACs.
    return dict(status='partial', macs=macs, gmacs=macs/1e9, gflops=2*macs/1e9,
                counted_mac_operators={k: v for k, v in operators.items() if k in MAC_OPERATORS},
                other_supported_operations={k: v for k, v in operators.items() if k not in MAC_OPERATORS},
                unsupported_operations=unsupported,
                coverage='partial native-request trace; custom/ignored ops and Python control flow are not certified complete')


def profile_summary(rows, planned):
    if planned != PROFILE_REQUESTS:
        raise ValueError('GMACs profiling must contain only the fixed sample')
    return single_sample_summary(rows)


def compare_history(rows, historical):
    if not historical.is_file():
        return dict(compared=0, status='history_unavailable')
    with historical.open() as stream:
        saved = [json.loads(line) for line in stream if line.strip()]
    if len(saved) < len(rows):
        raise ValueError('Incomplete APE history for post-run audit')
    differences = []
    for row, old in zip(rows, saved):
        if row['filename'] != old['filename'] or row['actual_expression'] != old['caption']:
            raise ValueError('Historical identity mismatch in post-run audit')
        if row['pred_xyxy'] != old['pred_xyxy']:
            differences.append(row['index'])
    return dict(compared=len(rows), differing_indices=differences,
                policy='disclose, never replace current predictions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('plan', 'all'), default='all')
    parser.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    import torch
    import cv2
    if sys.version_info[:2] != (3, 10) or str(torch.__version__) != '2.3.1+cu121':
        raise ValueError('Use accepted Python3.10 / Torch2.3.1+cu121 APE environment')
    diagnostic = args.diagnostic_limit is not None or args.phase == 'plan'
    allowed = ROOT/('runs/efficiency_diagnostics/ape' if diagnostic else 'runs/efficiency_rgb/ape')
    output = args.output.resolve()
    if not output.is_relative_to(allowed.resolve()) or output == allowed.resolve():
        raise ValueError(f'Output must be a fresh run directory below {allowed}')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'.efficiency.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    contract = json.loads(CONTRACT.read_text())
    for name, expected in contract['sources_and_outputs_before'].items():
        # Check source invariants here; complete accepted outputs are separately
        # protected by the contract test, not reread in the measured interval.
        if name.startswith(('scripts/', 'vendor/')) and sha256(ROOT/name) != expected:
            raise ValueError(f'Accepted APE baseline source changed: {name}')
    records, indices, plan, baseline = workload()
    source_names = ['scripts/'+name for name in (
        'evaluate_ape_rgb_efficiency.py', 'ape_rgb_efficiency_runtime.py',
        'ape_rgb_efficiency_bootstrap.py', 'rgb_efficiency_support.py', 'rgb_efficiency_single_sample.py',
        'custom_tasks/ape_rgb_efficiency.sh')]
    protocol = dict(method='APE-L_D FP32', modality='RGB', diagnostic_only=diagnostic,
                    diagnostic_limit=args.diagnostic_limit, batch_size=1, concurrency=1,
                    baseline_contract_sha256=sha256(CONTRACT),
                    sources_sha256={name: sha256(ROOT/name) for name in source_names},
                    warmup_requests=20, formal_requests=2104, repetitions=1,
                    nvml_target_interval_ms=10, mac_rule='one multiply-accumulate = one MAC',
                    gpu_exclusivity='operator-confirmed; benchmark does not inspect or enforce other PIDs',
                    gmac_workload=PROFILE_POLICY,
                    profiling='same process and loaded model, after saved timing, fixed FLIR/test index0 only, partial coverage disclosed',
                    execution='one model load, one20-request warmup, measure then profile',
                    nvml_sampler='in-process thread, target10ms; actual sampling gaps recorded',
                    timing_start='CPU decoded original BGR image ready, before native preprocessing',
                    timing_end='CPU selected box or invalid available, CUDA synchronized',
                    io_iou_load_warmup='excluded from request timer')
    for name, value in (('protocol.json', protocol), ('workload.json', plan)):
        path = output/name
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError(f'Refusing to mix protocols/workloads in {output}')
        atomic_json(path, value)
    print(f'Preflight: RGB FLIR/test=2104, train warmup=20, batch=1; phase={args.phase}; diagnostic={diagnostic}', flush=True)
    if args.phase == 'plan':
        return
    if any((output/(phase+'_requests.jsonl')).exists() for phase in ('measure', 'profile')):
        raise ValueError('Use a fresh run directory; partial timing/profiling streams cannot be resumed or overwritten')
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES for this single-card benchmark')
    if not diagnostic and os.environ.get('CUDA_LAUNCH_BLOCKING', '0') != '0':
        raise ValueError('Formal efficiency must not use CUDA_LAUNCH_BLOCKING diagnostics')
    sampler = NvmlSampler()
    phase = 'startup'
    try:
        sampler.start()
        started = time.perf_counter()
        runtime = Runtime('cuda:0')
        torch.cuda.synchronize()
        startup_seconds = time.perf_counter()-started
        metadata = dict(environment=environment(torch), parameters=parameter_counts(runtime.predictor.model),
                        startup_seconds=startup_seconds, precision=runtime.parameter_dtypes,
                        generation_tokens='not applicable: APE is not an autoregressive text decoder')
        metadata.update(pid=os.getpid(), model_load_count=1, model_instance_id=id(runtime.predictor.model))
        atomic_json(output/'runtime.json', metadata)
        sampler.set_phase('warmup')
        def image_for(record):
            path = baseline.resolve_image(baseline.IMAGE_ROOT/record[0])
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot decode original RGB: {path}')
            return image
        with (output/'warmup.jsonl').open('x') as stream:
            for i in indices:
                record = records['train'][i]
                image = image_for(record)
                pred, score = runtime(image, record)
                torch.cuda.synchronize()
                append(stream, dict(identity(i, record, 'train'), pred_xyxy=pred, score=score))
        print('warmup: 20/20; model loaded once; starting measure then profile in this PID', flush=True)
        for phase in ('measure', 'profile'):
            stage_started = time.perf_counter()
            rows_file = output/(phase+'_requests.jsonl')
            torch.cuda.reset_peak_memory_stats()
            if phase == 'measure':
                sampler.set_phase('measured')
            rows = []
            planned = (args.diagnostic_limit or 2104) if phase == 'measure' else PROFILE_REQUESTS
            from verify_mllm_zero_shot import box_iou_float32
            with rows_file.open('x') as stream:
                for i, record in enumerate(records['test'][:planned]):
                    image = image_for(record)  # decode excluded from timer and profiling
                    row = dict(identity(i, record, 'test'), original_width=image.shape[1], original_height=image.shape[0])
                    if phase == 'measure':
                        torch.cuda.synchronize()
                        begin = time.perf_counter_ns()
                        pred, score = runtime(image, record)
                        torch.cuda.synchronize()
                        end = time.perf_counter_ns()
                        row.update(request_seconds=(end-begin)/1e9, pred_xyxy=pred, score=score,
                                   iou=box_iou_float32(pred, row['gt_xyxy']) if pred else 0.,
                                   parse_status='no_instance' if pred is None else 'native_top_score',
                                   raw_answer='not applicable: native Instances output, no text answer')
                    else:
                        try:
                            validate_profile_sample(row)
                            row.update(profile_request(runtime, image, expression(record)))
                            torch.cuda.synchronize()
                        except Exception as error:
                            row.update(status='trace_failed', error=repr(error), traceback=traceback.format_exc())
                    append(stream, row)
                    rows.append(row)
                    if (i+1) % 20 == 0 or i+1 == planned:
                        print(f'{phase}: {i+1}/{planned}', flush=True)
            if phase == 'measure':
                sampler.set_phase('measure_finished')
                sampler.stop()
            torch_peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                               reserved_bytes=torch.cuda.max_memory_reserved())
            summary = timing_summary(rows) if phase == 'measure' else profile_summary(rows, planned)
            summary.update(diagnostic_only=diagnostic,
                           complete_formal_result=not diagnostic and (
                               (phase == 'measure' and len(rows) == 2104) or
                               (phase == 'profile' and summary['complete_workload'])),
                           pytorch_peak_memory=torch_peaks, nvml=sampler.summary(),
                           stage_wall_seconds=time.perf_counter()-stage_started,
                           pid=os.getpid(), model_instance_id=id(runtime.predictor.model),
                           warmup_reused=True, model_load_count=1)
            if phase == 'measure':
                # Read-only AFTER timing; a mismatch is disclosed, never replaced
                # with a historical prediction. Selection does not consult GT.
                historical = ROOT/'runs/custom_official_rgb/ape/full/rgbtvg_flir/test_predictions.jsonl'
                summary['historical_box_comparison'] = compare_history(rows, historical)
            if sampler.errors:
                summary['complete_formal_result'] = False
            if phase == 'profile':
                summary.pop('nvml', None)
                summary.pop('pytorch_peak_memory', None)
                summary['memory_scope'] = 'timed pass only; see measure_summary.json'
            atomic_json(output/(phase+'_summary.json'), summary)
            if phase == 'measure':
                with (output/'measure_nvml_samples.jsonl').open('x') as stream:
                    for row in sampler.samples:
                        append(stream, row)
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        atomic_json(output/(phase+'_failure.json'), dict(error=repr(error), traceback=traceback.format_exc(),
                                                            complete_formal_result=False))
        raise
    finally:
        sampler.stop()
        sampler.close()


if __name__ == '__main__':
    main()
