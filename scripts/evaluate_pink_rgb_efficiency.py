#!/usr/bin/env python3
"""One-process PINK RGB efficiency run on complete FLIR/test."""
import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'vendor/Pink-official')]

import torch
from PIL import Image

from datasets.rgbt_grounding import split_path
from evaluate_pink import MODEL_REVISION, gt_box, sha256
from pink_protocol import build_prompts, parse_response
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
SPLIT_ROOT = DATA / 'ref_data_shuffled'
HISTORY = ROOT / 'runs/custom_official_rgb/pink/full'
ACCEPTED = ROOT / 'configs/efficiency/pink.json'
CHECKPOINT = ROOT / 'checkpoints/pink-refcoco'
BASE_CHECKPOINT = ROOT / 'checkpoints/llama2-7b-chat'
VISION_CHECKPOINT = ROOT / 'checkpoints/clip-vit-large-patch14'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
EXPECTED_VERSIONS = {'torch': '2.3.1+cu121', 'torchvision': '0.18.1',
                     'transformers': '4.38.2', 'accelerate': '0.27.2',
                     'sentencepiece': '0.2.0'}
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL row: {path}')
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'Expected JSON objects in {path}')
    return rows


def resolve_rgb(filename):
    path = IMAGE_ROOT / str(filename)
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
    expected_python = ROOT.parents[1] / 'miniconda3/envs/pytorch2.3.1/bin/python3.10'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured PINK Python: {expected_python}')
    actual = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    if actual != EXPECTED_VERSIONS or torch.__version__ != EXPECTED_VERSIONS['torch']:
        raise ValueError(f'PINK runtime differs: expected {EXPECTED_VERSIONS}, got {actual}; '
                         f'torch runtime={torch.__version__}')
    import transformers
    import torchvision
    import timm
    return dict(packages=actual, python=sys.executable, python_version=sys.version,
                torch=torch.__version__, torch_file=torch.__file__,
                transformers_file=transformers.__file__, torchvision_file=torchvision.__file__,
                timm_file=timm.__file__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def verify_manifest(path, expected):
    current = json.loads((path / 'integrity_verified.json').read_text(encoding='utf-8'))
    if current != expected:
        raise ValueError(f'PINK checkpoint manifest differs: {path}')
    for relative, digest in current['sha256'].items():
        asset = path / relative
        if not asset.is_file() or sha256(asset) != digest:
            raise ValueError(f'PINK asset checksum mismatch: {asset}')
    return current


def load_plan():
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    protocol_path = HISTORY / 'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    if accepted != protocol:
        raise ValueError('Accepted PINK RGB protocol differs from the complete historical run')
    if accepted.get('model') != 'SY-Xuan/Pink_RefCOCO' or accepted['checkpoint_integrity'].get('revision') != MODEL_REVISION:
        raise ValueError('PINK checkpoint identity differs from accepted RGB')
    if (accepted.get('rgb_only') is not True or accepted.get('target_dataset_training') is not False
            or accepted.get('record_limit') is not None or accepted.get('seed') != 0):
        raise ValueError('PINK RGB protocol is not full zero-shot evaluation')
    if accepted.get('runtime_versions') != EXPECTED_VERSIONS:
        raise ValueError('Accepted PINK runtime differs from efficiency environment')
    if accepted.get('parser_sha256') != sha256(ROOT / 'scripts/pink_protocol.py'):
        raise ValueError('PINK parser source changed since accepted RGB run')
    if accepted.get('runtime_loader_sha256') != sha256(ROOT / 'scripts/pink_runtime.py'):
        raise ValueError('PINK runtime loader changed since accepted RGB run')

    verify_manifest(CHECKPOINT, accepted['checkpoint_integrity'])
    verify_manifest(BASE_CHECKPOINT, accepted['base_integrity'])
    verify_manifest(VISION_CHECKPOINT, accepted['vision_integrity'])
    package_manifest = accepted['source_sha256']
    for relative, digest in package_manifest.items():
        path = ROOT / 'vendor/Pink-official' / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'PINK official source changed: {relative}')
    if sha256(CHECKPOINT / 'config.json') != accepted['checkpoint_configuration_sha256']['config.json']:
        raise ValueError('PINK checkpoint config changed')
    for name, digest in accepted['checkpoint_configuration_sha256'].items():
        if sha256(CHECKPOINT / name) != digest:
            raise ValueError(f'PINK checkpoint configuration changed: {name}')
    current_base = json.loads((BASE_CHECKPOINT / 'integrity_verified.json').read_text())
    for name, digest in accepted['official_base_sha256'].items():
        if current_base.get('sha256', {}).get(name) != digest:
            raise ValueError(f'PINK Llama official base shard changed: {name}')

    runtime_environment = environment()
    extra_versions = {name: importlib.metadata.version(name) for name in accepted['versions']}
    if extra_versions != accepted['versions']:
        raise ValueError(f'PINK supplemental runtime versions differ: {extra_versions}')
    runtime_environment['additional_packages'] = extra_versions
    train_path = split_path(SPLIT_ROOT, DATASET, 'train')
    test_path = split_path(SPLIT_ROOT, DATASET, 'test')
    train_hash, test_hash = sha256(train_path), sha256(test_path)
    for split, digest in (('train', train_hash), ('test', test_hash)):
        if accepted['annotations'][DATASET][split] != digest:
            raise ValueError(f'PINK FLIR/{split} annotation hash differs from accepted RGB')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} PINK FLIR/test rows, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for _, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError('Empty PINK FLIR expression')
        resolve_rgb(record[0])
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))

    history_rows = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history_rows) != REQUESTS:
        raise ValueError(f'Canonical PINK RGB history incomplete: {len(history_rows)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history_rows)):
        gt = gt_box(record)
        if any(row.get(key) != value for key, value in dict(
                index=index, filename=record[0], caption=str(record[3]), input_phrase=str(record[3]),
                gt_xyxy=gt).items()):
            raise ValueError(f'Accepted PINK RGB identity mismatch at FLIR/test/{index}')
        decoded = parse_response(row['response'], row['width'], row['height'])
        if (row.get('pred_xyxy') != decoded['pred_xyxy']
                or row.get('normalized_box') != decoded['normalized_box']):
            raise ValueError(f'Accepted PINK RGB parser mismatch at FLIR/test/{index}')
        expected_iou = box_iou_float32(decoded['pred_xyxy'], gt) if decoded['pred_xyxy'] is not None else 0.0
        if abs(float(row.get('iou', -1)) - expected_iou) > 1e-5:
            raise ValueError(f'Accepted PINK RGB IoU mismatch at FLIR/test/{index}')

    warm_prompts = build_prompts([str(record[3]) for record in train], seed=0)
    test_prompts = build_prompts([str(record[3]) for record in test], seed=0)
    for index, row in enumerate(history_rows):
        if row.get('prompt') != test_prompts[index]:
            raise ValueError(f'Accepted PINK RGB prompt identity mismatch at FLIR/test/{index}')
    train_history = read_jsonl(HISTORY / DATASET / 'train_predictions.jsonl')
    if len(train_history) != len(train):
        raise ValueError('PINK accepted FLIR/train is incomplete')
    for index, record in warmup:
        row = train_history[index]
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('prompt') != warm_prompts[index]):
            raise ValueError(f'PINK original train prompt differs for warmup index {index}')
    return accepted, runtime_environment, train_path, test_path, warmup, warm_prompts, list(enumerate(test)), test_prompts, history_rows


def load_model(output_dir, device):
    from pink_runtime import load_model as load_pink_model
    return load_pink_model(CHECKPOINT, BASE_CHECKPOINT, device, output_dir)


def request(tokenizer, model, image_processor, record, index, prompt, device,
            split='test', timed=False, profile=False):
    image_path = resolve_rgb(record[0])
    gt = gt_box(record)
    started = time.perf_counter_ns() if timed else None
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    image_tensor = image_processor(image).unsqueeze(0).to(device)
    encoded = tokenizer([prompt], return_tensors='pt', padding='longest',
                        max_length=tokenizer.model_max_length, truncation=True).to(device)

    def infer():
        with torch.inference_mode():
            output_ids = model.generate(encoded.input_ids, images=image_tensor,
                has_images=[True], attention_mask=encoded.attention_mask,
                do_sample=False, num_beams=1, temperature=0.7, max_new_tokens=1024)
        response_ids = output_ids[:, encoded.input_ids.shape[1]:]
        response = tokenizer.batch_decode(response_ids, skip_special_tokens=True)[0].strip()
        parsed = parse_response(response, width, height)
        return dict(width=width, height=height, prompt=prompt,
                    input_tokens=int(encoded.input_ids.shape[1]),
                    output_tokens=int(response_ids.shape[1]), response=response,
                    response_token_ids=response_ids[0].detach().cpu().tolist(), **parsed)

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
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               input_phrase=str(record[3]), gt_xyxy=gt)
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
    accepted, versions, train_path, test_path, warmup, warm_prompts, test, test_prompts, history = load_plan()
    print(f'Preflight: PINK RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; original224/BICUBIC/mixed precision/greedy1024; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one GPU; visible device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/pink').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)

    source_paths = [Path(__file__), ROOT / 'scripts/pink_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/custom_tasks/pink_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_pink.py',
                    ROOT / 'scripts/pink_runtime.py', ROOT / 'scripts/pink_protocol.py',
                    ROOT / 'scripts/pink_rgbt_dependencies.py', ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='PINK official RGB REC', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        current_rgb_evaluator_sha256=sha256(ROOT / 'scripts/evaluate_pink.py'),
        historical_evaluator_hash_recorded=False,
        accepted_rgb_parser_sha256=accepted['parser_sha256'],
        accepted_rgb_runtime_loader_sha256=accepted['runtime_loader_sha256'],
        checkpoint_integrity=accepted['checkpoint_integrity'],
        base_integrity=accepted['base_integrity'], vision_integrity=accepted['vision_integrity'],
        environment=versions, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        execution='one original PINK FP16/mixed-precision model load; 20 image-disjoint FLIR/train warmups; '
                  'all FLIR/test requests timed and saved; reuse same model for fixed FLIR/test index0 GMAC profile; '
                  'no model reload, extra warmup, or changed seed policy',
        measurement_boundary='same PINK RGB request: native 224 BICUBIC CLIP transform, official prompt fixed '
                             'by per-split seed-zero RNG stream, original mixed-precision generate and official '
                             'four-decimal parser; CUDA synchronized; IoU and writes excluded',
        preprocessing=accepted['preprocessing'], precision=accepted['precision'],
        prompt_policy=accepted['prompt'], generation=accepted['generation'],
        parsing=accepted['parsing'], seed_policy='original model loader RNG unchanged; '
                  'per-split local seed-zero prompt RNG, including unused GroundingCaption draws',
        warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose RGB image filename is absent from complete FLIR/test',
        batch_size=1, concurrency=1, invalid_policy=accepted['metric'],
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}))

    selected_test = test[:2] if args.smoke_only else test

    sampler = NvmlSampler()
    sampler_closed = False
    model = tokenizer = image_processor = None
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        tokenizer, model, image_processor = load_model(output, device)
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='unique registered PINK parameters including registered CLIP vision model',
                            model_class=type(model).__name__,
                            parameter_dtypes={str(dtype): sum(p.numel() for p in model.parameters() if p.dtype == dtype)
                                              for dtype in {p.dtype for p in model.parameters()}},
                            model_runtime=json.loads((output / 'model_runtime.json').read_text()),
                            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                            load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(tokenizer, model, image_processor, record, index,
                              warm_prompts[index], device, split='train')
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
            for done, (index, record) in enumerate(selected_test, 1):
                row = request(tokenizer, model, image_processor, record, index,
                              test_prompts[index], device, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == len(selected_test):
                    os.fsync(stream.fileno())
                    invalid = sum(item['invalid'] for item in measured)
                    print(f'rgbtvg_flir/test {done}/{len(selected_test)} '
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
                       nvml=nvml, complete_formal_result=(not args.smoke_only and len(measured) == REQUESTS
                                                         and not nvml['sampling_errors']))
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        profile = request(tokenizer, model, image_processor, record, index,
                          test_prompts[index], device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'pred_xyxy', 'prompt', 'response_token_ids')})
        profile_summary = single_sample_summary([profile])
        profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
        if args.smoke_only:
            keys = ('prompt', 'response', 'response_token_ids', 'pred_xyxy')
            matches = [all(row.get(key) == history[row['index']].get(key) for key in keys)
                       for row in measured]
            if not all(matches):
                raise RuntimeError('PINK smoke predictions differ from historical RGB outputs')
            if not profile_summary['successfully_traced'] or nvml['sampling_errors']:
                raise RuntimeError('PINK smoke profiler or NVML validation failed')
            if not all(profile['timing_prediction_equal'].values()):
                raise RuntimeError('PINK profiled output differs from first timed request')
            atomic_json(output / 'smoke_summary.json', dict(
                passed=True, diagnostic_only=True, pid=os.getpid(), model_instance_id=id(model),
                model_load_count=1, warmup_requests=len(warmup), timed_requests=len(measured),
                matches_accepted_rgb=matches, profile_success=profile_summary['successfully_traced'],
                profile_gmacs=profile['gmacs'], nvml_errors=nvml['sampling_errors']))
            print('PINK GPU smoke passed: 20 warmups, 2 timed requests, saved summaries, '
                  'same-model fixed profile; historical prompts/tokens/boxes match', flush=True)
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
