#!/usr/bin/env python3
"""Measure PR1 RGB efficiency on FLIR/test with its original RGB inference path."""
import argparse
from collections import Counter
from functools import partial
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts/pr1_runtime_shims'), str(ROOT / 'scripts'), str(ROOT)]

import torch
from PIL import Image

from datasets.rgbt_grounding import split_path
from pr1_protocol import build_prompt, parse_response
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
SPLIT_ROOT = DATA / 'ref_data_shuffled'
CHECKPOINT = ROOT / 'checkpoints/pr1-grounding'
HISTORY = ROOT / 'runs/custom_official_rgb/pr1/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUPS = 20
EXPECTED = {'torch': '2.8.0', 'transformers': '4.57.1', 'qwen-vl-utils': '0.0.14', 'vllm': '0.10.2'}
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL: {path}')
    return [json.loads(line) for line in raw.splitlines()]


def resolve_image(filename):
    path = IMAGE_ROOT / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        for prefix in ('../../', '../../'):
            if str(target).startswith(prefix):
                mapped = ROOT.parents[1] / str(target)[len(prefix):]
                if mapped.is_file():
                    return mapped
    raise FileNotFoundError(path)


def worker_initialize(model):
    model.eval()
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError('PR1 has unresolved meta parameters')
    return dict(model_class=type(model).__name__,
                parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                parameter_dtypes={str(dtype): sum(parameter.numel() for parameter in model.parameters()
                                                  if parameter.dtype == dtype)
                                  for dtype in {parameter.dtype for parameter in model.parameters()}},
                model_dtype=str(next(model.parameters()).dtype))


def worker_rpc_call(worker, func):
    import cloudpickle
    return cloudpickle.dumps(func(worker.model_runner.model))


def count_profile_ops(profiler):
    counted, other, omitted = Counter(), Counter(), Counter()
    for event in profiler.key_averages():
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


def worker_profile_start(model):
    if hasattr(model, '_pr1_rgb_eff_profiler'):
        raise RuntimeError('A PR1 profile is already active')
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        with_flops=True, record_shapes=False, profile_memory=False)
    profiler.__enter__()
    model._pr1_rgb_eff_profiler = profiler
    return dict(started=True)


def worker_profile_stop(model):
    profiler = getattr(model, '_pr1_rgb_eff_profiler', None)
    if profiler is None:
        raise RuntimeError('No PR1 profile is active')
    torch.cuda.synchronize()
    profiler.__exit__(None, None, None)
    del model._pr1_rgb_eff_profiler
    return count_profile_ops(profiler)


class Runtime:
    def __init__(self, device, *, enforce_eager=False):
        import cloudpickle
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        self.processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
        self.engine = LLM(model=str(CHECKPOINT), gpu_memory_utilization=0.7,
                          enforce_eager=enforce_eager)
        self.sampling = SamplingParams(temperature=0, repetition_penalty=1.05,
                                       max_tokens=512, skip_special_tokens=False)
        self.loading = self.apply_model(worker_initialize)[0]
        self.request_count = 0

    def apply_model(self, function):
        import cloudpickle
        values = self.engine.collective_rpc(cloudpickle.dumps(partial(worker_rpc_call, func=function)))
        return [cloudpickle.loads(value) for value in values]

    def generate(self, image_path, expression, profile=False):
        from qwen_vl_utils import process_vision_info
        with Image.open(image_path) as source:
            image = source.convert('RGB')
        width, height = image.size
        messages = [dict(role='user', content=[dict(type='image', image=str(image_path)),
                                                dict(type='text', text=build_prompt(expression))])]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        tokenized = self.processor(text=[prompt], images=image_inputs,
                                   padding=True, return_tensors='pt')
        if profile:
            self.apply_model(worker_profile_start)
        generated = self.engine.generate(
            [dict(prompt=prompt, multi_modal_data=dict(image=image_inputs[0]))],
            sampling_params=self.sampling, use_tqdm=False)
        answer = generated[0].outputs[0]
        if profile:
            profile_ops = self.apply_model(worker_profile_stop)[0]
        else:
            profile_ops = {}
        response = answer.text
        parsed = parse_response(response, width, height)
        result = dict(width=width, height=height, prompt=prompt,
                      input_tokens=int(tokenized['input_ids'].shape[1]),
                      output_tokens=len(answer.token_ids), response=response,
                      response_token_ids=list(answer.token_ids), finish_reason=answer.finish_reason,
                      **parsed, **profile_ops)
        self.request_count += 1
        return result


def load_plan():
    protocol_path = HISTORY / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    if (protocol.get('model') != 'Kangheng/PR1-Qwen2-VL-2B-Grounding'
            or protocol.get('official_model_card_revision') != '5188f825279a9c11a212678f35baf12631b55070'
            or protocol.get('official_code_revision') != 'e0b4b2cdb4e2207beb8945bff60c8917a4d6dc38'):
        raise ValueError('PR1 accepted RGB identity differs')
    if protocol.get('runtime_versions') != EXPECTED:
        raise ValueError(f'PR1 historical runtime differs: {protocol.get("runtime_versions")}')
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != protocol.get('checkpoint_integrity'):
        raise ValueError('PR1 checkpoint manifest differs from accepted RGB')
    for relative, digest in integrity['sha256'].items():
        if sha256(CHECKPOINT / relative) != digest:
            raise ValueError(f'PR1 checkpoint checksum mismatch: {relative}')
    code = ROOT / 'vendor/PR1/eval/evaluate_grounding.py'
    if sha256(code) != protocol.get('official_zero_shot_source_sha256'):
        raise ValueError('PR1 official evaluation source differs')
    if sha256(ROOT / 'scripts/pr1_protocol.py') != protocol.get('parser_sha256'):
        raise ValueError('PR1 parser source differs from accepted RGB')
    versions = {name: importlib.metadata.version(name) for name in EXPECTED}
    if versions != EXPECTED or torch.__version__.split('+', 1)[0] != EXPECTED['torch']:
        raise ValueError(f'PR1 efficiency environment differs: expected={EXPECTED}, got={versions}, torch={torch.__version__}')
    extra_versions = {name: importlib.metadata.version(name) for name in protocol['versions']}
    if extra_versions != protocol['versions']:
        raise ValueError(f'PR1 supplemental runtime differs: expected={protocol["versions"]}, got={extra_versions}')
    import transformers
    import vllm
    from qwen_vl_utils import process_vision_info
    train_path = split_path(SPLIT_ROOT, DATASET, 'train')
    test_path = split_path(SPLIT_ROOT, DATASET, 'test')
    for name, path in (('train', train_path), ('test', test_path)):
        if protocol['annotations'][DATASET][name] != sha256(path):
            raise ValueError(f'PR1 FLIR/{name} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test rows, got {len(test)}')
    test_names = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train) if str(row[0]) not in test_names][:WARMUPS]
    if len(warmup) != WARMUPS:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmup rows')
    for row in warmup + list(enumerate(test)):
        if not str(row[1][3]).strip():
            raise ValueError('Empty PR1 expression')
        resolve_image(row[1][0])
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted PR1 RGB test is incomplete: {len(history)}/{REQUESTS}')
    for index, (record, saved) in enumerate(zip(test, history)):
        expected = dict(index=index, filename=record[0], caption=str(record[3]),
                        input_phrase=str(record[3]), gt_xyxy=gt_box(record))
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Accepted PR1 RGB identity mismatch at FLIR/test/{index}')
        decoded = parse_response(saved['response'], saved['width'], saved['height'])
        if any(saved.get(key) != value for key, value in decoded.items()):
            raise ValueError(f'Accepted PR1 RGB parse mismatch at FLIR/test/{index}')
    env = dict(packages=versions, python=sys.executable, python_version=sys.version,
               torch=torch.__version__, torch_file=torch.__file__, additional_packages=extra_versions,
               transformers_file=transformers.__file__, vllm_file=vllm.__file__,
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
               process_vision_info=str(process_vision_info.__module__))
    return protocol, env, train_path, test_path, warmup, list(enumerate(test)), history


def make_row(result, record, index, split, seconds=None):
    gt = gt_box(record)
    pred = result['pred_xyxy']
    iou = float(box_iou_float32(pred, gt)) if pred is not None else 0.0
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               input_phrase=str(record[3]), gt_xyxy=gt, iou=iou, **result)
    if seconds is not None:
        row['request_seconds'] = seconds
    return row


def replay_profile(source, output, record, accepted, env):
    """Expose the worker's matrix operations hidden by CUDA graphs in the timed run."""
    protocol = json.loads((source / 'protocol.json').read_text())
    original = json.loads((source / 'profile_summary.json').read_text())
    with (source / 'measure_requests.jsonl').open() as stream:
        timed = json.loads(next(stream))
    validate_profile_sample(timed)
    if (protocol['checkpoint_integrity'] != accepted['checkpoint_integrity']
            or protocol['environment']['packages'] != env['packages']
            or timed['filename'] != record[0] or timed['caption'] != record[3]):
        raise ValueError('PR1 timed run and replay have different weights, packages or sample')
    runtime = Runtime('cuda:0', enforce_eager=True)
    if runtime.loading != original['loading']:
        raise ValueError('PR1 replay model differs from the original worker')
    result = runtime.generate(resolve_image(record[0]), str(record[3]), profile=True)
    for key in ('prompt', 'response', 'response_token_ids', 'input_tokens',
                'output_tokens', 'pred_xyxy', 'finish_reason'):
        if result[key] != timed[key] or result[key] != original[key]:
            raise ValueError(f'PR1 first-request replay mismatch: {key}')
    if not result['gmacs'] or result['profiler_ops_without_flop_estimate'].get('cudaGraphLaunch'):
        raise ValueError('PR1 eager trace failed')
    summary = dict(profile_sample=PROFILE_SAMPLE, source_run=source.name,
                   status=result['status'], parameter_count=runtime.loading['parameter_count'],
                   checkpoint_sha256=accepted['checkpoint_integrity']['sha256']['model.safetensors'],
                   replay=result, single_sample_partial_gmacs=result['gmacs'],
                   coverage='vLLM enforce_eager=True, cold first request, profiler-supported MACs only')
    atomic_json(output / 'profile_summary.json', summary)
    print(f"PR1 matched timed output. {result['gmacs']} GMACs in eager mode", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--replay-profile-from', type=Path,
                        help='Profile only test[0] in eager mode and verify the original timed output')
    args = parser.parse_args()
    accepted, env, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: PR1 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; '
          'batch=1; official native dynamic resolution/auto dtype/greedy512; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one GPU; visible device_count={torch.cuda.device_count()}')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/pr1').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    if args.replay_profile_from:
        replay_profile(args.replay_profile_from, output, test[0][1], accepted, env)
        return
    input_hashes = {DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}
    source_paths = [Path(__file__), ROOT / 'scripts/pr1_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/custom_tasks/pr1_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_pr1.py',
                    ROOT / 'scripts/pr1_protocol.py', ROOT / 'scripts/pr1_rgbt_dependencies.py',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='PR1-Grounding-2B original RGB REC', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        checkpoint_integrity=accepted['checkpoint_integrity'], official_code_revision=accepted['official_code_revision'],
        environment=env, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        preprocessing=accepted['preprocessing'], precision=accepted['precision'], prompt=accepted['prompt'],
        generation=accepted['generation'], parsing=accepted['parsing'],
        execution='one native vLLM model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timed and saved; '
                  'same engine instance reused for one fixed FLIR/test index0 GMAC profile',
        timing_boundary='PIL image open, original AutoProcessor/chat template/process_vision_info, vLLM generation, '
                        'response decode, official PR1 parser and CUDA synchronization; metric/write time excluded',
        warmup_count=WARMUPS, warmup_policy='first 20 FLIR/train rows whose RGB filename is absent from FLIR/test',
        test_count=REQUESTS, batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution ops only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False, annotations=input_hashes))

    selected = test[:2] if args.smoke_only else test
    sampler = NvmlSampler()
    runtime = None
    closed = False
    stage = 'startup'
    try:
        sampler.start()
        torch.manual_seed(0)
        load_started = time.perf_counter()
        runtime = Runtime('cuda:0')
        torch.cuda.synchronize(0)
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.engine), model_load_count=1,
                            loading=runtime.loading,
                            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
        torch.cuda.reset_peak_memory_stats(0)

        stage = 'warmup'
        sampler.set_phase(stage)
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                runtime.generate(resolve_image(record[0]), str(record[3]))
                stream.write(json.dumps(dict(index=index, filename=record[0], phase='warmup')) + '\n')
                stream.flush()
                if done == WARMUPS:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUPS}', flush=True)

        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        stage = 'measure'
        sampler.set_phase(stage)
        measured = []
        started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(selected, 1):
                torch.cuda.synchronize(0)
                request_started = time.perf_counter()
                result = runtime.generate(resolve_image(record[0]), str(record[3]))
                torch.cuda.synchronize(0)
                row = make_row(result, record, index, 'test', time.perf_counter() - request_started)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == len(selected):
                    os.fsync(stream.fileno())
                    n = len(measured)
                    print(f'rgbtvg_flir/test {done}/{len(selected)} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/n:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/n:.2f} '
                          f'invalid={sum(item["pred_xyxy"] is None for item in measured)} '
                          f'elapsed={time.perf_counter()-started:.1f}s', flush=True)

        wall = time.perf_counter() - started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(sample, allow_nan=False) + '\n' for sample in sampler.samples)
            stream.flush(); os.fsync(stream.fileno())
        sampler.close(); closed = True
        summary = timing_summary(measured)
        summary.update(**runtime_info, model_request_count=runtime.request_count,
                       wall_seconds=wall, complete_formal_result=(not args.smoke_only and len(measured) == REQUESTS),
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(0),
                                                reserved_bytes=torch.cuda.max_memory_reserved(0)), nvml=nvml)
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        sampler = NvmlSampler()
        closed = False
        sampler.start(); sampler.set_phase('profile')
        profiled_result = runtime.generate(resolve_image(record[0]), str(record[3]), profile=True)
        torch.cuda.synchronize(0)
        sampler.stop(); nvml_profile = sampler.summary()
        with (output / 'profile_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(sample, allow_nan=False) + '\n' for sample in sampler.samples)
            stream.flush(); os.fsync(stream.fileno())
        sampler.close(); closed = True
        profile = make_row(profiled_result, record, index, 'test')
        profile.update(**runtime_info, model_request_count=runtime.request_count,
                       model_reused=True, model_reloaded=False, extra_warmup=False,
                       fixed_sample=PROFILE_SAMPLE,
                       prediction_equal={key: profile.get(key) == measured[0].get(key)
                                         for key in ('response', 'response_token_ids', 'pred_xyxy', 'prompt')},
                       nvml=nvml_profile)
        profile_summary = single_sample_summary([profile])
        profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        if args.smoke_only:
            comparable = ('response', 'response_token_ids', 'pred_xyxy')
            matches = [all(row.get(key) == history[row['index']].get(key) for key in comparable)
                       for row in measured]
            if not all(matches):
                raise RuntimeError('PR1 smoke output differs from accepted historical RGB predictions')
            if (not profile_summary['successfully_traced'] or nvml['sampling_errors']
                    or nvml_profile['sampling_errors']):
                raise RuntimeError('PR1 smoke profile or NVML sampling failed')
            if not all(profile['prediction_equal'].values()):
                raise RuntimeError('PR1 profiled request differs from its timed request')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, timed_requests=len(measured), warmup_requests=len(warmup),
                model_load_count=1, same_model_instance=True, matches_accepted_rgb=matches,
                gmacs_status=profile.get('status'), gmacs=profile.get('gmacs')))
            print('PR1 GPU smoke passed: 20 warmups, 2 timed requests, historical outputs match, '
                  'same engine instance profiled', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error),
                    traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if not closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
