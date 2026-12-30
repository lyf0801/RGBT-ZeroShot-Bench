#!/usr/bin/env python3
"""One-process RGB efficiency evaluation for the accepted Hi-Token REC path."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]
from datasets.rgbt_grounding import split_path
from hitoken_protocol import build_prompt, parse_response
from rgb_efficiency_single_sample import PROFILE_SAMPLE, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
CHECKPOINT = ROOT / 'checkpoints/hi-token'
SAVED_RGB = ROOT / 'runs/custom_official_rgb/hitoken/full'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAX_NEW_TOKENS = 128
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
EXPECTED_VERSIONS = {
    'torch': '2.10.0', 'torchvision': '0.25.0', 'transformers': '4.56.2',
    'Pillow': '11.3.0', 'huggingface-hub': '0.36.2',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith('\n'):
                raise ValueError(f'Incomplete retained row: {path}:{number}')
            if line.strip():
                rows.append(json.loads(line))
    return rows


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def image_path(filename):
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    # Resolve a relocated image link without changing the source data.
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            candidate = ROOT.parents[1] / target[len(prefix):]
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(path)


def environment():
    actual = {}
    for name in EXPECTED_VERSIONS:
        actual[name] = importlib.metadata.version(name)
    if actual != EXPECTED_VERSIONS:
        raise ValueError(f'Hi-Token RGB environment differs from retained run: {actual}')
    expected_python = ROOT / '.venvs/hitoken/bin/python'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the accepted Hi-Token interpreter: {expected_python}')
    import transformers
    expected_module = expected_python.parent.parent / f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/transformers/__init__.py'
    if not Path(transformers.__file__).samefile(expected_module):
        raise ValueError(f'Transformers imported outside the Hi-Token environment: {transformers.__file__}')
    return dict(versions=actual, executable=sys.executable, python=sys.version,
                torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                module_files=dict(torch=torch.__file__, transformers=transformers.__file__),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                rng_policy='accepted greedy generation; no additional seed or sampling')


def load_plan():
    protocol = json.loads((SAVED_RGB / 'protocol.json').read_text())
    expected = dict(
        model='xyzzzh/Hi-Token', rgb_only=True, target_dataset_training=False,
        record_limit=None,
        preprocessing='official AutoProcessor from checkpoint; original RGB; native dynamic size; no resize override',
        precision='official torch_dtype=auto (BF16 checkpoint); no quantization',
        prompt='Please provide the bounding box coordinate of the region this sentence describes: {expression}.',
        generation=dict(max_new_tokens=128, do_sample=False, use_cache=True),
        parsing='retain special tokens; 12 axis/place-value tokens; indices/999 * original width,height; no GT selection')
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f'Retained Hi-Token RGB protocol differs: {key}')
    if protocol.get('parser_sha256') != sha256(ROOT / 'scripts/hitoken_protocol.py'):
        raise ValueError('Hi-Token parser source changed since the accepted RGB run')
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text())
    if integrity != protocol.get('checkpoint_integrity'):
        raise ValueError('Hi-Token checkpoint manifest differs from accepted RGB run')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Hi-Token checkpoint checksum mismatch: {path}')
    annotations = {}
    records = {}
    for split in ('train', 'test'):
        path = split_path(DATA / 'ref_data_shuffled', DATASET, split)
        digest = sha256(path)
        if digest != protocol['annotations'][DATASET][split]:
            raise ValueError(f'FLIR/{split} annotation changed')
        annotations[split] = digest
        records[split] = torch.load(path, map_location='cpu', weights_only=False)
    if len(records['test']) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, got {len(records["test"])}')
    test_names = {str(row[0]) for row in records['test']}
    warmup = [(i, row) for i, row in enumerate(records['train'])
              if str(row[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmup requests')
    test = list(enumerate(records['test']))
    history = read_jsonl(SAVED_RGB / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Retained FLIR/test predictions incomplete: {len(history)}')
    for index, (record, old) in enumerate(zip(records['test'], history)):
        expected_identity = dict(index=index, filename=record[0], caption=str(record[3]),
                                input_phrase=str(record[3]), gt_xyxy=gt_box(record))
        if any(old.get(key) != value for key, value in expected_identity.items()):
            raise ValueError(f'Retained RGB request identity differs at test/{index}')
        decoded = parse_response(old['response'], old['width'], old['height'])
        if old.get('pred_xyxy') != decoded['pred_xyxy'] or old.get('coordinate_indices') != decoded['coordinate_indices']:
            raise ValueError(f'Retained RGB Hi-Token decoding differs at test/{index}')
        iou = box_iou_float32(old['pred_xyxy'], expected_identity['gt_xyxy']) if old['pred_xyxy'] is not None else 0.0
        if abs(iou - old['iou']) > 1e-6:
            raise ValueError(f'Retained RGB IoU differs at test/{index}')
    if records['test'][0][0] != PROFILE_SAMPLE['filename'] or str(records['test'][0][3]) != PROFILE_SAMPLE['caption']:
        raise ValueError('Fixed GMAC sample is no longer FLIR/test index 0')
    return protocol, annotations, warmup, test, history


def prepare(processor, row):
    path = image_path(row[0])
    with Image.open(path) as source:
        image = source.convert('RGB')
    width, height = image.size
    expression = str(row[3])
    messages = [dict(role='user', content=[dict(type='image'),
                dict(type='text', text=build_prompt(expression))])]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], padding=True, return_tensors='pt')
    return path, image, width, height, expression, prompt, inputs


def generate(model, processor, prepared, device, profile=False):
    _, image, width, height, expression, prompt, inputs = prepared
    inputs = inputs.to(device)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                           do_sample=False, use_cache=True)
            torch.cuda.synchronize(device)
    else:
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                       do_sample=False, use_cache=True)
        torch.cuda.synchronize(device)
    response_ids = generated[:, inputs.input_ids.shape[1]:]
    response = processor.batch_decode(response_ids, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)[0]
    decoded = parse_response(response, width, height)
    result = dict(response=response, response_token_ids=response_ids[0].detach().cpu().tolist(),
                  prompt=prompt, width=width, height=height, **decoded)
    if profile:
        counted, other, omitted = Counter(), Counter(), Counter()
        for event in trace.key_averages():
            flops = int(event.flops or 0)
            if flops and event.key in MAC_OPERATORS:
                counted[event.key] += flops
            elif flops:
                other[event.key] += flops
            else:
                omitted[event.key] += int(event.count)
        macs = sum(counted.values())
        result.update(status='partial' if macs else 'no_supported_mac_estimate',
                      gmacs=macs / 2e9 if macs else None,
                      gflops=macs / 1e9 if macs else None,
                      profiler_flops_by_operator=dict(counted),
                      profiler_non_mac_flops_by_operator=dict(other),
                      profiler_ops_without_flop_estimate=dict(omitted))
    return result


def attach(row, prepared, result):
    gt = gt_box(row)
    result['gt_xyxy'] = gt
    result['iou'] = float(box_iou_float32(result['pred_xyxy'], gt)) if result['pred_xyxy'] is not None else 0.0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, annotations, warmup, test, history = load_plan()
    print(f'Preflight: Hi-Token RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native AutoProcessor/BF16/greedy128; fixed GMAC sample=test index0', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/hitoken').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/hitoken_rgb_efficiency.sh',
                    ROOT / 'scripts/hitoken_protocol.py']
    atomic_json(output / 'protocol.json', dict(
        method='Hi-Token-3B', modality='RGB', accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB / 'protocol.json'), accepted_inference_protocol=accepted,
        environment=packages, source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in source_files},
        execution='one processor/model load; 20 image-disjoint train warmups; full FLIR/test timing; same model fixed index0 profile; no reload or extra warmup',
        measurement_boundary='PIL decode and disk read before timer; native processor, tokenization, H2D, greedy generate and official 12-token decode inside timer; CUDA synchronized; IoU and writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first20 FLIR/train records whose image filename is absent from all FLIR/test records',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution ops only; 1GMAC=1e9 MAC; 1MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations=annotations))
    sampler = NvmlSampler()
    closed = False
    stage = 'startup'
    try:
        sampler.start()
        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            CHECKPOINT, torch_dtype='auto', device_map='cuda:0', local_files_only=True).eval()
        model.requires_grad_(False)
        torch.cuda.synchronize()
        unique = {id(parameter): parameter for parameter in model.parameters()}
        parameter_count = sum(parameter.numel() for parameter in unique.values())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), processor_instance_id=id(processor),
                       model_load_count=1, parameter_count=parameter_count,
                       parameter_count_b=parameter_count / 1e9,
                       parameter_scope='all loaded Hi-Token parameters, shared Parameter objects counted once',
                       weight_dtype=str(next(model.parameters()).dtype),
                       attention=getattr(model.config, '_attn_implementation', None),
                       processor_class=type(processor.image_processor).__name__)
        atomic_json(output / 'runtime.json', dict(**runtime, loading_seconds=time.perf_counter() - started,
                                                  gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        device = torch.device('cuda:0')
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'; sampler.set_phase(stage); started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (_, row) in enumerate(warmup, 1):
                result = generate(model, processor, prepare(processor, row), device)
                result.update(index=done - 1, split='train', filename=str(row[0]), caption=str(row[3]), input_phrase=str(row[3]))
                attach(row, None, result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == WARMUP:
                    print(f'warmup {done}/{WARMUP} elapsed={time.perf_counter()-started:.1f}s', flush=True)

        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
        stage = 'measure'; sampler.set_phase(stage); measured = []; started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (index, row) in enumerate(test, 1):
                prepared = prepare(processor, row)
                torch.cuda.synchronize(device); begin = time.perf_counter_ns()
                result = generate(model, processor, prepared, device)
                torch.cuda.synchronize(device)
                result['request_seconds'] = (time.perf_counter_ns() - begin) / 1e9
                result.update(index=index, split='test', filename=str(row[0]), caption=str(row[3]), input_phrase=str(row[3]))
                attach(row, prepared, result); measured.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == REQUESTS:
                    valid = sum(r['pred_xyxy'] is not None for r in measured)
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} Acc50={100*sum(r["iou"]>=.5 for r in measured)/done:.2f} '
                          f'Acc70={100*sum(r["iou"]>=.7 for r in measured)/done:.2f} invalid={done-valid} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        wall = time.perf_counter() - started
        sampler.set_phase('measure_finished'); sampler.stop(); nvml = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(device), reserved_bytes=torch.cuda.max_memory_reserved(device))
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
            stream.writelines(json.dumps(row) + '\n' for row in sampler.samples); stream.flush(); os.fsync(stream.fileno())
        sampler.close(); closed = True
        summary = timing_summary(measured)
        summary.update(**runtime, wall_seconds=wall, pytorch_peak_memory=peaks, nvml=nvml,
                       complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'; index, row = test[0]
        validate_profile_sample(dict(index=index, filename=str(row[0]), caption=str(row[3]), split='test'))
        profile = generate(model, processor, prepare(processor, row), device, profile=True)
        profile.update(index=index, split='test', filename=str(row[0]), caption=str(row[3]), input_phrase=str(row[3]))
        attach(row, None, profile)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                           for key in ('prompt', 'response', 'pred_xyxy', 'coordinate_indices')})
        profile_for_summary = {}
        profile_for_summary.update(profile)
        profile_for_summary['status'] = profile.get('status', 'no_supported_mac_estimate')
        computed = single_sample_summary([profile_for_summary])
        computed.update(**profile)
        atomic_json(output / 'profile_summary.json', computed)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error), traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if not closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
