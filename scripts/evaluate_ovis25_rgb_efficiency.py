#!/usr/bin/env python3
"""One-process Ovis2.5 RGB efficiency run on complete FLIR/test."""
import argparse
from collections import Counter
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
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import torch

from datasets.rgbt_grounding import split_path
from evaluate_ovis25 import DATASETS, REVISION, SPLITS, decode_boxes, gt_box
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_DATA = DATA / 'image_data'
SPLIT_ROOT = DATA / 'ref_data_shuffled'
HISTORY = ROOT / 'runs/custom_official_rgb/ovis25/full'
ACCEPTED = ROOT / 'configs/efficiency/ovis25.json'
MODEL = ROOT / 'checkpoints/ovis2.5-9b'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
EXPECTED_VERSIONS = {'torch': '2.8.0', 'transformers': '4.51.3', 'tokenizers': '0.21.4',
                     'accelerate': '1.11.0'}
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL row: {path}')
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'Expected JSON objects in {path}')
    return rows


def resolve_rgb(filename):
    path = IMAGE_DATA / 'rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        if target.is_file():
            return target
        for prefix in ('../../', '../../'):
            if str(target).startswith(prefix):
                relocated = ROOT.parents[1] / str(target)[len(prefix):]
                if relocated.is_file():
                    return relocated
    raise FileNotFoundError(path)


def environment():
    expected_python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured Python 3.12 base: {expected_python}')
    actual = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    if actual != EXPECTED_VERSIONS or torch.__version__.split('+')[0] != EXPECTED_VERSIONS['torch']:
        raise ValueError(f'Ovis2.5 RGB runtime differs: expected {EXPECTED_VERSIONS}, got {actual}; '
                         f'torch runtime={torch.__version__}')
    import transformers
    import tokenizers
    return dict(packages=actual, python=sys.executable, python_version=sys.version,
                torch=torch.__version__, torch_file=torch.__file__,
                transformers_file=transformers.__file__, tokenizers_file=tokenizers.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(HISTORY, ACCEPTED)
    if accepted.get('model') != 'ATH-MaaS/Ovis2.5-9B' or accepted.get('revision') != REVISION:
        raise ValueError('Accepted Ovis2.5 checkpoint identity mismatch')
    if accepted.get('input_modality') != 'RGB' or accepted.get('limit') is not None:
        raise ValueError('Accepted Ovis2.5 history is not complete RGB-only evaluation')
    if accepted.get('runtime_versions') != EXPECTED_VERSIONS:
        raise ValueError('Ovis2.5 dependency versions differ from accepted RGB')
    if sha256(ROOT / 'scripts/evaluate_ovis25.py') != accepted['evaluator_sha256']:
        raise ValueError('Ovis2.5 RGB evaluator source has changed since accepted run')
    integrity = json.loads((MODEL / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != accepted['checkpoint_integrity']:
        raise ValueError('Ovis2.5 checkpoint manifest differs from accepted RGB')
    if integrity.get('repo') != accepted['model'] or integrity.get('revision') != REVISION:
        raise ValueError('Ovis2.5 checkpoint repository/revision mismatch')
    for relative, digest in integrity['sha256'].items():
        path = MODEL / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Ovis2.5 checkpoint hash mismatch: {path}')

    train_path = split_path(SPLIT_ROOT, DATASET, 'train')
    test_path = split_path(SPLIT_ROOT, DATASET, 'test')
    if (accepted['annotations'][f'{DATASET}/train'] != sha256(train_path)
            or accepted['annotations'][f'{DATASET}/test'] != sha256(test_path)):
        raise ValueError('Ovis2.5 FLIR train/test annotations differ from accepted RGB')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} Ovis2.5 FLIR/test rows, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for _, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError('Empty Ovis2.5 FLIR expression')
        resolve_rgb(record[0])
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted Ovis2.5 RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        gt = gt_box(record)
        if any(row.get(key) != value for key, value in dict(
                index=index, filename=record[0], caption=str(record[3]), gt_xyxy=gt).items()):
            raise ValueError(f'Accepted Ovis2.5 history identity mismatch at FLIR/test/{index}')
        pred = row.get('pred_xyxy')
        expected_iou = box_iou_float32(pred, gt) if pred is not None else 0.0
        if abs(float(row.get('iou', -1)) - expected_iou) > 1e-6:
            raise ValueError(f'Accepted Ovis2.5 history IoU mismatch at FLIR/test/{index}')
    return accepted, environment(), train_path, test_path, warmup, list(enumerate(test)), history


def load_model(device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), torch_dtype=torch.bfloat16, trust_remote_code=True,
        low_cpu_mem_usage=True, local_files_only=True).eval().to(device)
    return model


def request(model, record, index, device, split='test', timed=False, profile=False):
    image_path = resolve_rgb(record[0])
    gt = gt_box(record)
    started = time.perf_counter_ns() if timed else None
    from PIL import Image

    with Image.open(image_path) as image_source:
        image = image_source.convert('RGB')
        width, height = image.size
    phrase = ' '.join(str(record[3]).split())
    prompt = f'Find the <ref>{phrase}</ref> in the image. Please provide the bounding box coordinates.'
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]

    def infer():
        ids, pixels, grids = model.preprocess_inputs(
            messages=messages, add_generation_prompt=True, enable_thinking=False)
        ids = ids.to(device)
        pixels = pixels.to(device=device, dtype=torch.bfloat16)
        grids = grids.to(device)
        with torch.inference_mode():
            output = model.generate(inputs=ids, pixel_values=pixels, grid_thws=grids,
                enable_thinking=False, enable_thinking_budget=False,
                do_sample=False, max_new_tokens=1024)
        response = model.text_tokenizer.decode(output[0], skip_special_tokens=True)
        pred, error = decode_boxes(response, width, height)
        return dict(width=width, height=height, grid_thws=grids.detach().cpu().tolist(),
                    prompt=prompt, response=response, pred_xyxy=pred, parse_error=error,
                    input_tokens=int(ids.shape[-1]), output_tokens=int(output.shape[-1]))

    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = infer()
            torch.cuda.synchronize(device)
        result.update(count_profile_ops(trace))
    else:
        result = infer()
        torch.cuda.synchronize(device)
    elapsed = (time.perf_counter_ns() - started) / 1e9 if timed else None
    pred = result['pred_xyxy']
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]), gt_xyxy=gt)
    row.update(result)
    row.update(iou=box_iou_float32(pred, gt) if pred is not None else 0.0,
               invalid=pred is None)
    if timed:
        row['request_seconds'] = elapsed
    return row


def count_profile_ops(trace):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(0)
    accepted, versions, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: Ovis2.5-9B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native dynamic448-1792/BF16/SDPA/greedy1024; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one GPU; visible device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/ovis25').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)

    source_paths = [Path(__file__), ROOT / 'scripts/ovis25_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/custom_tasks/ovis25_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_ovis25.py',
                    ROOT / 'scripts/ovis25_rgbt_dependencies.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='Ovis2.5-9B official RGB REC', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        accepted_rgb_evaluator_sha256=accepted['evaluator_sha256'],
        checkpoint_integrity=accepted['checkpoint_integrity'], environment=versions,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        execution='one native Ovis2.5 BF16 model load; 20 image-disjoint FLIR/train warmups; '
                  'all FLIR/test requests timed and saved; reuse same model for fixed FLIR/test index0 GMAC profile; '
                  'no model reload, reseeding, or extra warmup',
        measurement_boundary='same original RGB evaluator request: read RGB, preserve expression whitespace collapse, '
                             'native model.preprocess_inputs dynamic resolution, BF16 generate non-thinking greedy1024, '
                             'native normalized box decode; CUDA synchronized; IoU and writes excluded',
        preprocessing=accepted['preprocessing'], prompt=accepted['prompt'], output_protocol=accepted['output'],
        generation=accepted['generation'], invalid_policy=accepted['invalid_policy'],
        precision=accepted['precision'], attention=accepted['attention'], seed=accepted['seed'],
        warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose image is absent from complete FLIR/test',
        batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}))

    if args.smoke_only:
        model = None
        sampler = None
        sampler_closed = False
        try:
            sampler = NvmlSampler()
            sampler.start()
            sampler.set_phase('smoke_load')
            model = load_model(device)
            torch.cuda.synchronize(device)
            sampler.set_phase('smoke_inference')
            first = request(model, test[0][1], 0, device)
            profile = request(model, test[0][1], 0, device, profile=True)
            profile_summary = single_sample_summary([profile])
            sampler.stop()
            nvml = sampler.summary()
            sampler.close()
            sampler_closed = True
            result = dict(gpu=torch.cuda.get_device_name(0), model_class=type(model).__name__,
                          parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                          model_dtype=str(next(model.parameters()).dtype),
                          first_request_valid=not first['invalid'],
                          first_request_pred_xyxy=first['pred_xyxy'],
                          matches_accepted_rgb=(first['pred_xyxy'] == history[0].get('pred_xyxy')
                                                and first['response'] == history[0].get('response')),
                          profile_success=profile_summary['successfully_traced'],
                          profile_gmacs=profile.get('gmacs'), nvml=nvml)
            atomic_json(output / 'smoke_summary.json', result)
            print(f"Ovis2.5 GPU smoke passed: {result['gpu']}; model={result['model_class']}; "
                  f"dtype={result['model_dtype']}; valid_box={result['first_request_valid']}; "
                  f"matches_accepted_rgb={result['matches_accepted_rgb']}; "
                  f"profile_success=1/{result['profile_success']}; gmacs={result['profile_gmacs']}; "
                  f"nvml_errors={len(nvml['sampling_errors'])}", flush=True)
        except BaseException as error:
            atomic_json(output / 'smoke_failure.json', dict(error=repr(error),
                        traceback=traceback.format_exc()))
            raise
        finally:
            if sampler is not None and not sampler_closed:
                try:
                    sampler.stop()
                finally:
                    sampler.close()
        return

    sampler = NvmlSampler()
    sampler_closed = False
    model = None
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        model = load_model(device)
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='native model.parameters() count',
                            model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, record, index, device, split='train')
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % WARMUP == 0:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUP} '
                          f'elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'
        sampler.set_phase(stage)
        measured = []
        measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(test, 1):
                row = request(model, record, index, device, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == REQUESTS:
                    os.fsync(stream.fileno())
                    invalid = sum(item['invalid'] for item in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} '
                          f'Acc50={100*sum(item["iou"] >= .5 for item in measured)/done:.2f} '
                          f'Acc70={100*sum(item["iou"] >= .7 for item in measured)/done:.2f} '
                          f'invalid={invalid} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(sample, allow_nan=False) + '\n' for sample in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        invalid_count = sum(row['invalid'] for row in measured)
        summary.update(**runtime_info, wall_seconds=wall, invalid=invalid_count,
                       invalid_rate=invalid_count / len(measured),
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                reserved_bytes=torch.cuda.max_memory_reserved(device)),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        profile = request(model, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'pred_xyxy', 'prompt')})
        profile_summary = single_sample_summary([profile])
        profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error),
                    traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
