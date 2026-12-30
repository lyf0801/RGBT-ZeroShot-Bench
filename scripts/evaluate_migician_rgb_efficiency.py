#!/usr/bin/env python3
"""One-process Migician RGB efficiency run on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
CHECKPOINT = ROOT / 'checkpoints/migician'
HISTORY = ROOT / 'runs/custom_official_rgb/migician/full'
ACCEPTED = ROOT / 'configs/efficiency/migician.json'
OFFICIAL = ROOT / 'vendor/Migician/eval'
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
        raise ValueError(f'Use the configured Migician Python: {expected_python}')
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    expected = accepted['runtime_versions']
    package_names = {'torch': 'torch', 'transformers': 'transformers',
                     'qwen-vl-utils': 'qwen-vl-utils', 'flash-attn': 'flash-attn'}
    actual = {name: importlib.metadata.version(distribution)
              for name, distribution in package_names.items()}
    if actual != expected:
        raise ValueError(f'Migician runtime differs from accepted RGB: expected {expected}, got {actual}')
    if torch.__version__.split('+')[0] != expected['torch']:
        raise ValueError(f'Migician Torch version differs: {torch.__version__}')
    return dict(python=sys.executable, python_version=sys.version, packages=actual,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def verify_static(accepted):
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != accepted['checkpoint_integrity']:
        raise ValueError('Migician checkpoint manifest differs from accepted RGB')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Migician checkpoint SHA256 mismatch: {path}')
    for name, expected_hash in accepted['processor_configuration_sha256'].items():
        path = CHECKPOINT / name
        if sha256(path) != expected_hash:
            raise ValueError(f'Migician processor configuration changed: {name}')
    for filename, key in (('MIG_bench_eval.py', 'official_eval_sha256'),
                          ('utils.py', 'official_utils_sha256')):
        if sha256(OFFICIAL / filename) != accepted[key]:
            raise ValueError(f'Official Migician source hash changed: {filename}')
    if sha256(ROOT / 'scripts/migician_protocol.py') != accepted['parser_sha256']:
        raise ValueError('Migician official prompt/parser helper changed')
    commit = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/Migician'),
                                      'rev-parse', 'HEAD'], text=True).strip()
    if commit != accepted['official_code_revision']:
        raise ValueError(f'Migician official source commit differs: {commit}')


def load_plan(torch):
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    saved_protocol = json.loads((HISTORY / 'protocol.json').read_text(encoding='utf-8'))
    for key in ('checkpoint_integrity', 'official_model_card_revision', 'official_code_revision',
                'official_eval_sha256', 'official_utils_sha256', 'parser_sha256',
                'processor_configuration_sha256', 'runtime_versions', 'preprocessing',
                'precision', 'prompt', 'generation', 'parsing'):
        if saved_protocol.get(key) != accepted.get(key):
            raise ValueError(f'Accepted Migician RGB history differs from efficiency protocol: {key}')
    if accepted.get('rgb_only') is not True or accepted.get('target_dataset_training') is not False:
        raise ValueError('Accepted Migician protocol is not zero-shot RGB-only')
    runtime = environment()
    verify_static(accepted)

    from datasets.rgbt_grounding import split_path
    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        if accepted['annotations'][DATASET][split] != digest:
            raise ValueError(f'Migician FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} Migician FLIR/test rows, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty Migician expression at FLIR record {index}')
        resolve_rgb(record[0])

    from migician_protocol import parse_response
    from verify_mllm_zero_shot import box_iou_float32
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted Migician RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        gt = gt_box(record)
        parsed = parse_response(row.get('response', ''), row.get('width'), row.get('height'))
        expected_iou = (box_iou_float32(parsed['pred_xyxy'], gt)
                        if parsed['pred_xyxy'] is not None else 0.0)
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('input_phrase') != str(record[3])
                or row.get('gt_xyxy') != gt or row.get('pred_xyxy') != parsed['pred_xyxy']
                or abs(float(row.get('iou', -1)) - expected_iou) > 1e-5):
            raise ValueError(f'Accepted Migician RGB history identity/parser mismatch at FLIR/test/{index}')
    return accepted, runtime, train_path, test_path, warmup, list(enumerate(test)), hashes


def build_runtime():
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from migician_protocol import build_messages, parse_response
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(str(CHECKPOINT), local_files_only=True)
    model, loading = Qwen2VLForConditionalGeneration.from_pretrained(
        str(CHECKPOINT), torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2',
        device_map='cuda:0', local_files_only=True, output_loading_info=True)
    bad = {key: loading.get(key) for key in
           ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if loading.get(key)}
    if bad:
        raise RuntimeError(f'Migician checkpoint loading mismatch: {bad}')
    model.eval()
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError('Migician has unresolved meta parameters')
    return model, processor, build_messages, parse_response, process_vision_info, loading


def request(model, processor, build_messages, parse_response, process_vision_info,
            record, index, device, timed=False, profile=False, split='test'):
    import torch
    from PIL import Image
    from verify_mllm_zero_shot import box_iou_float32

    image_path = resolve_rgb(record[0])
    gt = gt_box(record)
    started = time.perf_counter_ns() if timed else None
    with Image.open(image_path) as source:
        rgb = source.convert('RGB')
    width, height = rgb.size
    messages = build_messages(image_path, str(record[3]))
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[prompt], images=image_inputs, padding=True,
                       return_tensors='pt').to(model.device)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=128)
            response_ids = generated[:, inputs.input_ids.shape[1]:]
            response = processor.batch_decode(response_ids, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0]
            parsed = parse_response(response, width, height)
            torch.cuda.synchronize(device)
        profile_fields = count_profile_ops(trace)
    else:
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=128)
        response_ids = generated[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(response_ids, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
        parsed = parse_response(response, width, height)
        torch.cuda.synchronize(device)
        profile_fields = {}
    pred = parsed['pred_xyxy']
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               input_phrase=str(record[3]), width=width, height=height, gt_xyxy=gt,
               response=response, response_token_ids=response_ids[0].detach().cpu().tolist(),
               **parsed, iou=box_iou_float32(pred, gt) if pred is not None else 0.0,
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
    print(f'Preflight: Migician-7B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; official BF16/FlashAttention2/dynamic-AR/greedy-config max128; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')

    from verify_mllm_zero_shot import box_iou_float32
    device = torch.device('cuda:0')
    if args.smoke_only:
        torch.manual_seed(1234)
        model, processor, build_messages, parse_response, process_vision_info, loading = build_runtime()
        torch.cuda.synchronize(device)
        row = request(model, processor, build_messages, parse_response, process_vision_info,
                      test[0][1], 0, device)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"response={row['response']!r}; box={row['pred_xyxy']}", flush=True)
        return

    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/migician').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/migician_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/migician_protocol.py', ROOT / 'scripts/evaluate_migician.py',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='Migician-7B (official MIG-Bench RGB pipeline)', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        environment=runtime_environment,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one original Migician model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; '
                  'reuse same model for fixed FLIR/test index0 GMACs; no reload or extra warmup',
        measurement_boundary='official RGB path: original image read, qwen2_process prompt, '
                             'process_vision_info, native AutoProcessor dynamic sizing, BF16 FlashAttention2 '
                             'generate(max_new_tokens=128), completion-only decode and official parser; CUDA synchronized',
        prompt=accepted['prompt'], generation=accepted['generation'], precision=accepted['precision'],
        preprocessing=accepted['preprocessing'], parsing=accepted['parsing'], seed=1234,
        seed_policy='single torch.manual_seed(1234) before model load, as official RGB evaluator; one continuous RNG stream through warmup, test, then profile',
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
        torch.manual_seed(1234)
        load_started = time.perf_counter()
        model, processor, build_messages, parse_response, process_vision_info, loading = build_runtime()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                       parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                       parameter_scope='Qwen2-VL Migician model parameters',
                       model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                       attention=model.config._attn_implementation,
                       generation_config=model.generation_config.to_dict(),
                       loading_info=loading, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                       load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, processor, build_messages, parse_response,
                              process_vision_info, record, index, device, split='train')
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
                row = request(model, processor, build_messages, parse_response,
                              process_vision_info, record, index, device, timed=True)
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
        profile = request(model, processor, build_messages, parse_response,
                          process_vision_info, record, index, device, profile=True)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'response_token_ids', 'pred_xyxy')})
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
