#!/usr/bin/env python3
"""Measure the accepted Artemis RGB pipeline on all FLIR/test requests."""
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

import evaluate_artemis_zenith as baseline
from artemis_rgb_efficiency_runtime import Runtime
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from rexseek_resume import append_row


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT/'runs/efficiency_rgb/artemis'
MODEL = ROOT/'checkpoints/artemis-3b'
DATA = ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
EXPECTED_TEST_SHA256 = '739f1354a44210c39583460f076612e3bbbc6afd3e6a05777c5e80505d15e2d0'
EXPECTED_TRAIN_SHA256 = 'a1be052b46361c2aab255923715e4c211b3452298d71e82f30ea2b0d50ff3882'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def portable_file(path):
    """Resolve a relocated stale absolute symlink without modifying data."""
    path = Path(path)
    if path.is_file():
        return path
    resolved = Path(os.path.realpath(path))
    old_home = Path('../..')
    if resolved.is_relative_to(old_home):
        relocated = ROOT.parents[1]/resolved.relative_to(old_home)
        if relocated.is_file():
            return relocated
    raise FileNotFoundError(path)


def warmup_indices(train, test):
    test_images = {str(row[0]) for row in test}
    indices = [i for i, row in enumerate(train) if str(row[0]) not in test_images][:20]
    if len(indices) != 20:
        raise ValueError('Fewer than 20 FLIR/train requests with images disjoint from FLIR/test')
    return indices


def identity(index, record, split):
    return dict(index=index, split=split, filename=str(record[0]),
                original_expression=str(record[3]), actual_expression=str(record[3]),
                gt_xyxy=baseline.gt_box(record))


def workload():
    paths = {split: baseline.split_path(DATA/'ref_data_shuffled',
                                        'rgbtvg_flir', split)
             for split in ('train', 'test')}
    records = {split: torch.load(path, map_location='cpu', weights_only=False)
               for split, path in paths.items()}
    if (len(records['test']) != 2104 or sha256(paths['test']) != EXPECTED_TEST_SHA256
            or sha256(paths['train']) != EXPECTED_TRAIN_SHA256):
        raise ValueError('FLIR train/test annotation identity differs from the accepted workload')
    indices = warmup_indices(records['train'], records['test'])
    images = DATA/'image_data/rgbtvg/rgbtvg-images/all/rgb'
    selected = [('train', i, records['train'][i]) for i in indices]
    selected += [('test', i, row) for i, row in enumerate(records['test'])]
    for split, index, row in selected:
        if not str(row[3]).strip():
            raise ValueError(f'Empty expression: {split}:{index}')
        portable_file(images/row[0])
    plan = dict(dataset='rgbtvg_flir', split='test', measured_requests=2104,
                formal_repetitions=1, batch_size=1, concurrent_requests=1,
                train_annotation_sha256=EXPECTED_TRAIN_SHA256,
                test_annotation_sha256=EXPECTED_TEST_SHA256,
                warmup_policy='first20 FLIR/train records whose image filename is absent from all FLIR/test records',
                warmup=[identity(i, records['train'][i], 'train') for i in indices],
                measured=[identity(i, row, 'test') for i, row in enumerate(records['test'])])
    return records, indices, plan, images


def count_parameters(model):
    unique = {id(parameter): parameter for parameter in model.parameters()}
    by_dtype = Counter(str(parameter.dtype) for parameter in unique.values())
    count = sum(parameter.numel() for parameter in unique.values())
    return dict(total_unique_parameters=count, total_unique_parameters_b=count/1e9,
                registered_requires_grad_parameters=sum(p.numel() for p in unique.values()
                                                        if p.requires_grad),
                parameters_by_dtype=dict(by_dtype),
                scope='all loaded Artemis vision/language/projector parameters; shared Parameter objects counted once',
                active_parameters='not inferred from total resident parameter count')


def environment():
    packages = {}
    for name in ('torch', 'torchvision', 'transformers', 'qwen-vl-utils',
                 'flash-attn', 'fvcore', 'safetensors', 'numpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    import flash_attn
    import transformers
    return dict(python=sys.version, executable=sys.executable, host=platform.node(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                device_name=torch.cuda.get_device_name(0), packages=packages,
                torch_threads=torch.get_num_threads(), omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                native_module_paths=dict(torch=torch.__file__, transformers=transformers.__file__,
                                         flash_attn=flash_attn.__file__),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                seeds='unchanged accepted Artemis RGB settings; greedy do_sample=False; no extra seed')


def read_rgb(path):
    with Image.open(path) as source:
        return source.convert('RGB')


def profile_request(runtime, image, phrase):
    """Profile the real complete request; report only PyTorch-counted ops."""
    activities = [torch.profiler.ProfilerActivity.CPU,
                  torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=False,
                                profile_memory=False, with_flops=True) as profiler:
        result = runtime(image, phrase)
        torch.cuda.synchronize()
    operators = {}
    other_flops = {}
    uncounted = {}
    mac_operators = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
    for event in profiler.key_averages():
        if event.flops and event.key in mac_operators:
            operators[event.key] = int(event.flops)
        elif event.flops:
            other_flops[event.key] = int(event.flops)
        else:
            uncounted[event.key] = int(event.count)
    gflops = sum(operators.values())/1e9
    # PyTorch's recognized matrix/convolution formulas count one MAC as two
    # floating-point operations; report both units without conflating them.
    return dict(status='partial', gflops=gflops, gmacs=gflops/2,
                profiler_flops_by_operator=operators,
                profiler_non_mac_flops_by_operator=other_flops,
                generated_tokens=result['generated_tokens'], processed_size=result['processed_size'],
                pred_xyxy=result['pred_xyxy'], response=result['response'],
                profiler_ops_without_flop_estimate=uncounted,
                unsupported='PyTorch profiler estimates only recognized matrix/convolution ops; custom attention and other ops may be omitted',
                coverage='PARTIAL, actual full generate request profiled; not whole-model certified')


def profile_summary(rows, planned):
    if planned != PROFILE_REQUESTS:
        raise ValueError('GMACs profiling must contain only the fixed sample')
    return single_sample_summary(rows)


def historical_comparison(rows):
    path = ROOT/'runs/custom_official_rgb/artemis/full/rgbtvg_flir/test_predictions.jsonl'
    if not path.is_file():
        raise FileNotFoundError(f'Accepted Artemis RGB predictions are required for post-run parity audit: {path}')
    saved = [json.loads(line) for line in path.open(encoding='utf8') if line.strip()]
    if len(saved) != 2104 or len(rows) > len(saved):
        raise ValueError(f'Historical Artemis test predictions have {len(saved)} rows; expected 2104')
    differing = []
    for index, (new, old) in enumerate(zip(rows, saved)):
        if (new['filename'] != old.get('filename') or new['actual_expression'] != old.get('caption')
                or new['gt_xyxy'] != old.get('gt_xyxy')):
            raise ValueError(f'Historical Artemis request identity mismatch at row {index}')
        if new['pred_xyxy'] != old.get('pred_xyxy'):
            differing.append(index)
    return dict(compared=len(rows), differing_indices=differing,
                policy='disclose only; never replace measured predictions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('plan', 'all'), default='all')
    parser.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.diagnostic_limit is not None
    allowed = ROOT/('runs/efficiency_diagnostics/artemis' if diagnostic else 'runs/efficiency_rgb/artemis')
    output = args.output.resolve()
    if not output.is_relative_to(allowed.resolve()) or output == allowed.resolve():
        raise ValueError(f'Output must be a unique run directory below {allowed}')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'.efficiency.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    records, warmup, plan, image_root = workload()
    accepted_protocol = ROOT/'runs/custom_official_rgb/artemis/full/protocol.json'
    accepted_settings = json.loads(accepted_protocol.read_text())
    for key, source in (('evaluator_sha256', ROOT/'scripts/evaluate_artemis_zenith.py'),
                        ('runtime_sha256', ROOT/'scripts/artemis_runtime_zenith.py')):
        if sha256(source) != accepted_settings[key]:
            raise ValueError(f'Accepted Artemis source differs from full RGB protocol: {source}')
    integrity = json.loads((MODEL/'integrity_verified.json').read_text())
    if (integrity.get('repo') != 'wayneicloud/Artemis-3B'
            or integrity.get('revision') != baseline.REVISION):
        raise ValueError('Artemis checkpoint provenance differs from accepted RGB evaluation')
    for shard in MODEL.glob('*.safetensors'):
        if shard.name not in integrity.get('sha256', {}):
            raise ValueError(f'Unverified Artemis weight shard: {shard.name}')
        if sha256(shard) != integrity['sha256'][shard.name]:
            raise ValueError(f'Artemis checkpoint SHA256 mismatch: {shard.name}')
    for name, expected in integrity.get('sha256', {}).items():
        candidate = MODEL/name
        if candidate.is_file() and sha256(candidate) != expected:
            raise ValueError(f'Artemis checkpoint asset SHA256 mismatch: {name}')
    if set(p.name for p in MODEL.glob('*.safetensors')) != {
            'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'}:
        raise ValueError('Unexpected Artemis checkpoint shard layout')
    source_files = [
        ROOT/'scripts/evaluate_artemis_zenith.py',
        ROOT/'scripts/artemis_runtime_zenith.py',
        ROOT/'vendor/Artemis_zenith/infer_artemis.py',
        ROOT/'vendor/Artemis_zenith/qwen_vl_utils/src/qwen_vl_utils/vision_process.py',
        Path(__file__).resolve(), ROOT/'scripts/artemis_rgb_efficiency_runtime.py',
        ROOT/'scripts/artemis_rgb_efficiency_bootstrap.py',
        ROOT/'scripts/rgb_efficiency_support.py', ROOT/'scripts/rgb_efficiency_single_sample.py',
        ROOT/'scripts/custom_tasks/artemis_rgb_efficiency.sh',
    ]
    protocol = dict(method='Artemis-3B', modality='RGB',
                    diagnostic_only=diagnostic, diagnostic_limit=args.diagnostic_limit, checkpoint=integrity,
                    source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
                    inference_protocol_sha256=sha256(ROOT/'runs/custom_official_rgb/artemis/full/protocol.json'),
                    input_modality='RGB', preprocessing='accepted single-image Qwen2.5-VL processor; native min/max pixels; no external resize',
                    prompt='author grounding prompt from pinned infer_artemis.py; copied verbatim by accepted runtime',
                    generation=dict(dtype='BF16', attention='flash_attention_2', do_sample=False,
                                    num_beams=1, max_new_tokens=1024, use_cache=True),
                    output='first valid final <answer> bbox; processed-pixel to original-image mapping; no GT selection',
                    batch_size=1, concurrent_requests=1, warmup_requests=20,
                    formal_requests=2104, repetitions=1,
                    nvml_target_interval_ms=10, gmac_workload=PROFILE_POLICY,
                    execution='one model process/load/warmup, save measure before profile',
                    nvml_sampler='in-process thread, actual sampling gaps recorded',
                    gmaccounting='1 multiply-accumulate = 1 MAC; derived GFLOPs = 2 FLOPs/MAC; partial operator coverage disclosed',
                    timing_start='original RGB image decoded to CPU PIL RGB and expression ready',
                    timing_end='final CPU bbox or invalid and decoded answer available; CUDA synchronized',
                    io_iou_warmup_profile='excluded from request timing')
    for name, value in (('protocol.json', protocol), ('workload.json', plan)):
        path = output/name
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError(f'Refusing protocol mismatch in {path}')
        atomic_json(path, value)
    print(f'Preflight: Artemis RGB FLIR/test=2104, train warmup=20, batch=1; '
          f'phase={args.phase}; diagnostic={diagnostic}', flush=True)
    if args.phase == 'plan':
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES for this single-card run')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Accepted Artemis RGB settings require BF16 support')
    if any((output/(phase+'_requests.jsonl')).exists() for phase in ('measure', 'profile')):
        raise FileExistsError(f'Use a fresh TASK_RUN_ID; refusing to resume/overwrite {output}')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') != '0':
        raise ValueError('Formal efficiency timing must not use CUDA_LAUNCH_BLOCKING')

    sampler = NvmlSampler()
    phase = 'startup'
    try:
        sampler.start()
        started = time.perf_counter()
        runtime = Runtime(MODEL, 'cuda:0', ROOT)
        torch.cuda.synchronize()
        startup_seconds = time.perf_counter()-started
        first_record = records['train'][warmup[0]]
        first_path = portable_file(image_root/first_record[0])
        first_image = read_rgb(first_path)
        parity_shapes = runtime.assert_path_image_parity(first_path, first_image, str(first_record[3]))
        atomic_json(output/'runtime.json',
                    dict(environment=environment(), parameters=count_parameters(runtime.model),
                         startup_seconds=startup_seconds, precision='BF16',
                         pid=os.getpid(), model_load_count=1, model_instance_id=id(runtime.model),
                         attention='flash_attention_2',
                         image_delivery_parity='path versus predecoded PIL processor tensors exactly equal',
                         parity_tensor_shapes=parity_shapes,
                         generation='accepted RGB greedy generation; do_sample=False; max_new_tokens=1024'))
        sampler.set_phase('warmup')
        with (output/'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, index in enumerate(warmup, 1):
                record = records['train'][index]
                image = read_rgb(portable_file(image_root/record[0]))
                result = runtime(image, str(record[3]))
                torch.cuda.synchronize()
                append_row(stream, dict(identity(index, record, 'train'), **result))
                if done % 20 == 0 or done == len(warmup):
                    print(f'warmup: {done}/{len(warmup)}', flush=True)
        for phase in ('measure', 'profile'):
            stage_started = time.perf_counter()
            rows_path = output/(phase+'_requests.jsonl')
            torch.cuda.reset_peak_memory_stats()
            if phase == 'measure':
                sampler.set_phase('measured')
            count = (args.diagnostic_limit or 2104) if phase == 'measure' else PROFILE_REQUESTS
            output_rows = []
            from verify_mllm_zero_shot import box_iou_float32
            with rows_path.open('x', encoding='utf8') as stream:
                for index, record in enumerate(records['test'][:count]):
                    image = read_rgb(portable_file(image_root/record[0]))
                    base = dict(identity(index, record, 'test'),
                                original_width=image.width, original_height=image.height)
                    if phase == 'measure':
                        torch.cuda.synchronize()
                        begin = time.perf_counter_ns()
                        result = runtime(image, str(record[3]))
                        torch.cuda.synchronize()
                        end = time.perf_counter_ns()
                        prediction = result['pred_xyxy']
                        base.update(result, request_seconds=(end-begin)/1e9,
                                    iou=box_iou_float32(prediction, base['gt_xyxy']) if prediction else 0.0,
                                    raw_answer=result['response'],
                                    parse_status=result['parse_error'] or 'valid_final_answer')
                    else:
                        try:
                            validate_profile_sample(base)
                            base.update(profile_request(runtime, image, str(record[3])))
                        except Exception as error:
                            base.update(status='trace_failed', error=repr(error),
                                        traceback=traceback.format_exc())
                    append_row(stream, base)
                    output_rows.append(base)
                    if (index+1) % 20 == 0 or index+1 == count:
                        print(f'{phase}: {index+1}/{count}', flush=True)
            if phase == 'measure':
                sampler.set_phase('measure_finished')
                sampler.stop()
            torch.cuda.synchronize()
            peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                         reserved_bytes=torch.cuda.max_memory_reserved())
            summary = (timing_summary(output_rows) if phase == 'measure'
                       else profile_summary(output_rows, count))
            if phase == 'measure':
                token_lengths = sorted(row['generated_tokens'] for row in output_rows)
                summary['generation_tokens'] = dict(
                    mean=sum(token_lengths)/len(token_lengths),
                    p95=token_lengths[min(int(.95*(len(token_lengths)-1)), len(token_lengths)-1)],
                    max=max(token_lengths),
                    generation_limit=1024,
                    requests_at_limit=sum(value >= 1024 for value in token_lengths))
            summary.update(diagnostic_only=diagnostic,
                           complete_formal_result=(not diagnostic and (
                               (phase == 'measure' and len(output_rows) == 2104) or
                               (phase == 'profile' and summary['complete_workload']))),
                           pytorch_peak_memory=peaks, nvml=sampler.summary(),
                           stage_wall_seconds=time.perf_counter()-stage_started,
                           pid=os.getpid(), model_instance_id=id(runtime.model), model_load_count=1,
                           warmup_reused=True, warmup_requests=20)
            if sampler.errors:
                summary['complete_formal_result'] = False
            if phase == 'measure':
                summary['historical_box_comparison'] = historical_comparison(output_rows)
            if phase == 'profile':
                summary.pop('nvml', None)
                summary.pop('pytorch_peak_memory', None)
                summary['memory_scope'] = 'timed pass only; see measure_summary.json'
            atomic_json(output/(phase+'_summary.json'), summary)
            if phase == 'measure':
                with (output/'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
                    stream.writelines(json.dumps(sample)+'\n' for sample in sampler.samples)
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        atomic_json(output/(phase+'_failure.json'),
                    dict(error=repr(error), traceback=traceback.format_exc(),
                         complete_formal_result=False))
        raise
    finally:
        sampler.stop()
        sampler.close()


if __name__ == '__main__':
    main()
