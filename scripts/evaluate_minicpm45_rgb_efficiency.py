#!/usr/bin/env python3
"""One-process MiniCPM-V-4.5 RGB efficiency run on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
CHECKPOINT = ROOT / 'checkpoints/minicpm-v-4_5'
HISTORY = ROOT / 'runs/custom_official_rgb/minicpm45/full'
ACCEPTED = ROOT / 'configs/efficiency/minicpm45.json'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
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


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def decode_boxes(text, width, height):
    answer = text.rsplit('</think>', 1)[-1]
    if '<think>' in answer:
        return None, 'unfinished_thinking'
    tags = re.findall(r'<box>(.*?)</box>', answer, re.S)
    if len(tags) != 1:
        return None, 'missing_or_multiple_native_boxes'
    parts = tags[0].split()
    if len(parts) != 4 or not all(value.isdigit() for value in parts):
        return None, 'malformed_native_box'
    x1, y1, x2, y2 = map(int, parts)
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return None, 'out_of_range_or_degenerate'
    return [x1 * width / 1000, y1 * height / 1000,
            x2 * width / 1000, y2 * height / 1000], None


def sample_seed(dataset, split, index):
    return int(hashlib.sha256(f'{dataset}/{split}/{index}'.encode()).hexdigest()[:8], 16)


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
    import torch
    expected_python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured MiniCPM Python: {expected_python}')
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    expected = accepted['runtime_versions']
    actual = {name: importlib.metadata.version(name)
              for name in ('torch', 'transformers', 'tokenizers', 'accelerate')}
    if actual != expected:
        raise ValueError(f'MiniCPM runtime differs from accepted RGB: expected {expected}, got {actual}')
    if torch.__version__.split('+')[0] != expected['torch']:
        raise ValueError(f'MiniCPM Torch version differs: {torch.__version__}')
    return dict(python=sys.executable, python_version=sys.version, packages=actual,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan(torch):
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    saved = json.loads((HISTORY / 'protocol.json').read_text(encoding='utf-8'))
    for key in ('model', 'revision', 'checkpoint_integrity', 'input_modality',
                'preprocessing', 'prompt', 'output', 'precision', 'generation',
                'invalid_policy', 'runtime_versions', 'attention', 'seed'):
        if saved.get(key) != accepted.get(key):
            raise ValueError(f'Accepted MiniCPM RGB history differs from efficiency protocol: {key}')
    if accepted.get('input_modality') != 'RGB' or accepted.get('limit') is not None:
        raise ValueError('Accepted MiniCPM protocol is not full RGB-only evaluation')
    runtime = environment()
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != accepted['checkpoint_integrity']:
        raise ValueError('MiniCPM checkpoint manifest differs from accepted RGB')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'MiniCPM checkpoint SHA256 mismatch: {path}')
    for name in ('config.json', 'generation_config.json', 'preprocessor_config.json',
                 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors.index.json'):
        if not (CHECKPOINT / name).is_file():
            raise FileNotFoundError(CHECKPOINT / name)
    import torch
    from datasets.rgbt_grounding import split_path
    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'MiniCPM FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} MiniCPM FLIR/test records, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty MiniCPM expression at FLIR record {index}')
        resolve_rgb(record[0])

    from verify_mllm_zero_shot import box_iou_float32
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted MiniCPM RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        phrase = ' '.join(str(record[3]).split())
        gt = gt_box(record)
        pred, error = decode_boxes(row.get('response', ''), row.get('width'), row.get('height'))
        expected_seed = sample_seed(DATASET, 'test', index)
        expected_iou = box_iou_float32(pred, gt) if pred is not None else 0.0
        expected_prompt = (f'Please provide the bounding box coordinate of the region this sentence describes: '
                           f'<ref>{phrase}</ref>')
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('prompt') != expected_prompt
                or row.get('sample_seed') != expected_seed or row.get('gt_xyxy') != gt
                or row.get('pred_xyxy') != pred or row.get('parse_error') != error
                or abs(float(row.get('iou', -1)) - expected_iou) > 1e-5):
            raise ValueError(f'Accepted MiniCPM RGB history identity/parser mismatch at FLIR/test/{index}')
    return accepted, runtime, train_path, test_path, warmup, list(enumerate(test)), hashes


def build_runtime():
    import torch
    from transformers import AutoModel, AutoProcessor, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT), trust_remote_code=True,
                                              local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(CHECKPOINT), trust_remote_code=True,
                                              local_files_only=True)
    model, loading = AutoModel.from_pretrained(
        str(CHECKPOINT), trust_remote_code=True, attn_implementation='sdpa',
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True, output_loading_info=True)
    bad = {key: loading.get(key) for key in
           ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if loading.get(key)}
    if bad:
        raise RuntimeError(f'MiniCPM checkpoint loading mismatch: {bad}')
    model = model.eval().to('cuda:0')
    return model, tokenizer, processor, loading


def request(model, tokenizer, processor, record, index, device,
            timed=False, profile=False, split='test'):
    import torch
    from PIL import Image
    from verify_mllm_zero_shot import box_iou_float32
    image_path = resolve_rgb(record[0])
    phrase = ' '.join(str(record[3]).split())
    prompt = f'Please provide the bounding box coordinate of the region this sentence describes: <ref>{phrase}</ref>'
    started = time.perf_counter_ns() if timed else None
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    sample_index = index
    torch.manual_seed(sample_seed(DATASET, split, sample_index))
    messages = [{'role': 'user', 'content': [prompt, image]}]
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                response = model.chat(image=None, msgs=messages, tokenizer=tokenizer,
                    processor=processor, sampling=True, max_new_tokens=1024,
                    max_inp_length=8192, use_image_id=True, enable_thinking=False)
            pred, error = decode_boxes(response, width, height)
            torch.cuda.synchronize(device)
        profile_fields = count_profile_ops(trace)
    else:
        with torch.inference_mode():
            response = model.chat(image=None, msgs=messages, tokenizer=tokenizer,
                processor=processor, sampling=True, max_new_tokens=1024,
                max_inp_length=8192, use_image_id=True, enable_thinking=False)
        pred, error = decode_boxes(response, width, height)
        torch.cuda.synchronize(device)
        profile_fields = {}
    gt = gt_box(record)
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               width=width, height=height, sample_seed=sample_seed(DATASET, split, sample_index),
               prompt=prompt, response=response, pred_xyxy=pred, parse_error=error,
               gt_xyxy=gt, iou=box_iou_float32(pred, gt) if pred is not None else 0.0,
               invalid=pred is None)
    row.update(profile_fields)
    if timed:
        row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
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
    import torch
    torch.set_num_threads(4)
    accepted, runtime_environment, train_path, test_path, warmup, test, hashes = load_plan(torch)
    print(f'Preflight: MiniCPM-V-4.5 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native model.chat BF16/SDPA/scale448/max_slices9/sampling1024; fixed GMAC sample=test index0',
          flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    if args.smoke_only:
        torch.manual_seed(0)
        model, tokenizer, processor, loading = build_runtime()
        row = request(model, tokenizer, processor, test[0][1], 0, device)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"response={row['response']!r}; box={row['pred_xyxy']}; seed={row['sample_seed']}", flush=True)
        return
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/minicpm45').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/minicpm45_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/evaluate_minicpm45.py', ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='MiniCPM-V-4.5 (official RGB model.chat path)', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        environment=runtime_environment,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one native MiniCPM model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; '
                  'reuse same model for fixed FLIR/test index0 GMACs; no reload or extra warmup',
        measurement_boundary='official RGB path: original image read, whitespace-folded referring expression, '
                             'native model.chat with PIL RGB image, native MiniCPMVProcessor scale_resolution=448 '
                             'and max_slice_nums=9, BF16 SDPA inference, native response decode; CUDA synchronized',
        preprocessing=accepted['preprocessing'], prompt=accepted['prompt'], output=accepted['output'],
        precision=accepted['precision'], generation=accepted['generation'],
        seed=accepted['seed'], seed_policy='same per-sample SHA-256 seed as official RGB evaluator',
        warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, accepted_model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        torch.manual_seed(0)
        model, tokenizer, processor, loading = build_runtime()
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                       parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                       parameter_scope='MiniCPM-V-4.5 model parameters',
                       model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                       attention='sdpa', loading_info=loading,
                       generation_config=model.generation_config.to_dict(),
                       gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                       load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, tokenizer, processor, record, index, device, split='train')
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
                row = request(model, tokenizer, processor, record, index, device, timed=True)
                measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % 20 == 0 or done == REQUESTS:
                    os.fsync(stream.fileno())
                    invalid = sum(item['invalid'] for item in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} '
                          f'Acc50={100*sum(item["iou"]>=.5 for item in measured)/done:.2f} '
                          f'Acc70={100*sum(item["iou"]>=.7 for item in measured)/done:.2f} '
                          f'invalid={invalid} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)

        wall = time.perf_counter() - measure_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(row, allow_nan=False) + '\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**runtime, wall_seconds=wall,
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                reserved_bytes=torch.cuda.max_memory_reserved(device)),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        profile = request(model, tokenizer, processor, record, index, device, profile=True)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'response_token_ids', 'pred_xyxy', 'sample_seed')})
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
