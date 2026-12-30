#!/usr/bin/env python3
"""GroundingPI RGB FLIR efficiency using its native Engine in one process."""
import argparse
import base64
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import mimetypes
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PI = ROOT/'vendor/GroundingPI'
sys.path[:0] = [str(PI), str(ROOT/'scripts'), str(ROOT)]

import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from groundingpi_protocol import prepare_phrase, pixel_box, build_refer_bbox_prompt
from grounding_pi.client import parse_response
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from rgb_efficiency_single_sample import PROFILE_SAMPLE, validate_profile_sample, single_sample_summary
from verify_mllm_zero_shot import box_iou_float32

SAVED_RGB = ROOT/'runs/custom_official_rgb/groundingpi/full'
DATA = ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
CHECKPOINT = ROOT/'checkpoints/groundingpi'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAX_TOKENS = 4096
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete prediction file: {path}')
    return [json.loads(line) for line in raw.splitlines()]


def gt_box(row):
    x, y, w, h = map(int, row[2])
    return [x, y, x+w, y+h]


def environment():
    import torchvision
    import transformers
    expected = {'torch': '2.9.1', 'torchvision': '0.24.1', 'transformers': '5.7.0'}
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected or torch.__version__.split('+')[0] != expected['torch']:
        raise ValueError(f'GroundingPI accepted RGB environment differs: {actual}, torch={torch.__version__}')
    expected_python = ROOT/'.venvs/groundingpi/bin/python'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the original GroundingPI interpreter: {expected_python}')
    bundled = (PI/'vendor/transformers/src/transformers').resolve()
    if not Path(transformers.__file__).resolve().is_relative_to(bundled):
        raise ValueError(f'Not using the accepted bundled Transformers fork: {transformers.__file__}')
    return dict(versions=actual, python=sys.version, executable=sys.executable,
                torch_file=torch.__file__, transformers_file=transformers.__file__,
                bundled_transformers_revision=json.loads((PI/'third_party/manifest.json').read_text())['dependencies']['transformers']['source_revision'],
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                torch_threads=torch.get_num_threads(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan():
    protocol = json.loads((SAVED_RGB/'protocol.json').read_text())
    expected = dict(model='GroundingPI/GroundingPI', rgb_only=True, record_limit=None,
                    max_tokens=MAX_TOKENS, precision='bfloat16', attention='sdpa',
                    image_max_token_num=512,
                    parsing='official grounding_pi.client.parse_response; first returned box; no GT selection',
                    coordinate_remap='official client: 0..999 -> original width-1 and height-1')
    differences = {key: (protocol.get(key), value) for key, value in expected.items() if protocol.get(key) != value}
    if differences:
        raise ValueError(f'Accepted RGB protocol differs: {differences}')
    if protocol.get('official_code_revision') != '090932430bbbeea004cfa461767ede7f563c0f3a':
        raise ValueError('Accepted GroundingPI code revision differs')
    current_integrity = json.loads((CHECKPOINT/'integrity_verified.json').read_text())
    if current_integrity != protocol['checkpoint_integrity']:
        raise ValueError('GroundingPI checkpoint manifest differs from accepted RGB run')
    for name, digest in current_integrity['sha256'].items():
        path = CHECKPOINT/name
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f'Checkpoint file integrity mismatch: {path}')
    for split in ('train', 'test'):
        annotation = split_path(DATA/'ref_data_shuffled', DATASET, split)
        if sha(annotation) != protocol['annotations'][DATASET][split]:
            raise ValueError(f'Accepted {split} annotation changed: {annotation}')
    train = torch.load(split_path(DATA/'ref_data_shuffled', DATASET, 'train'), map_location='cpu', weights_only=False)
    test = torch.load(split_path(DATA/'ref_data_shuffled', DATASET, 'test'), map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR test rows, got {len(test)}')
    test_names = {str(row[0]) for row in test}
    warmup = [(i, row) for i, row in enumerate(train) if str(row[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint original train requests')
    history = read_rows(SAVED_RGB/DATASET/'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted FLIR/test RGB predictions incomplete: {len(history)}')
    for i, (record, old) in enumerate(zip(test, history)):
        phrase = prepare_phrase(str(record[3]))
        if old.get('index') != i or old.get('filename') != record[0] or old.get('caption') != str(record[3]):
            raise ValueError(f'Accepted prediction identity differs at FLIR/test/{i}')
        if old.get('input_phrase') != phrase:
            raise ValueError(f'Accepted prompt/box identity differs at FLIR/test/{i}')
        if old.get('pred_xyxy') != pixel_box(old.get('normalized_box'), old['width'], old['height']):
            raise ValueError(f'Accepted coordinate remap differs at FLIR/test/{i}')
    profile = dict(index=0, filename=str(test[0][0]), caption=str(test[0][3]), dataset=DATASET, split='test')
    if profile['filename'] != PROFILE_SAMPLE['filename'] or profile['caption'] != PROFILE_SAMPLE['caption']:
        raise ValueError('Fixed GMAC sample no longer matches FLIR/test index 0')
    return protocol, warmup, list(enumerate(test)), history


def image_path(filename):
    return DATA/'image_data/rgbtvg/rgbtvg-images/all/rgb'/str(filename)


def make_body(image_path, caption):
    mime = mimetypes.guess_type(image_path.name)[0]
    if mime not in {'image/jpeg', 'image/png', 'image/webp'}:
        raise ValueError(f'Unsupported source image MIME type: {image_path}')
    phrase = prepare_phrase(str(caption))
    prompt = build_refer_bbox_prompt(phrase)
    encoded = base64.b64encode(image_path.read_bytes()).decode('ascii')
    return dict(model='groundingpi', temperature=0, max_tokens=MAX_TOKENS,
                skip_special_tokens=False, spaces_between_special_tokens=False,
                messages=[dict(role='user', content=[
                    dict(type='image_url', image_url=dict(url=f'data:{mime};base64,{encoded}')),
                    dict(type='text', text=prompt)])]), phrase, prompt


def decode(response, width, height):
    parsed = parse_response(response, task='bbox')
    boxes = [list(box) for pred in parsed.predictions for box in (pred.coordinates or ())] if parsed.valid else []
    normalized = boxes[0] if boxes else None
    return dict(raw_answer=parsed.raw_output, finish_reason=parsed.finish_reason,
                parse_error=parsed.parse_error, usage=parsed.usage,
                all_normalized_boxes=boxes, normalized_box=normalized,
                pred_xyxy=pixel_box(normalized, width, height))


def prepare_one(row):
    path = image_path(row[0])
    with Image.open(path) as source:
        image = source.convert('RGB')
    width, height = image.size
    body, phrase, prompt = make_body(path, row[3])
    return path, width, height, body, phrase, prompt


def run_one(engine, row, index, split, device, prepared=None, profile=False):
    path, width, height, body, phrase, prompt = prepared or prepare_one(row)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as profiler:
            response = engine.complete(body)
            torch.cuda.synchronize(device)
        result = decode(response, width, height)
        counted, omitted = Counter(), Counter()
        for event in profiler.key_averages():
            if event.flops and event.key in MAC_OPERATORS:
                counted[event.key] += int(event.flops)
            elif not event.flops:
                omitted[event.key] += int(event.count)
        flops = sum(counted.values())
        result.update(status='partial' if flops else 'no_supported_mac_estimate',
                      gmacs=flops/2e9 if flops else None,
                      gflops=flops/1e9 if flops else None,
                      profiler_flops_by_operator=dict(counted), profiler_ops_without_flop_estimate=dict(omitted))
    else:
        response = engine.complete(body)
        result = decode(response, width, height)
    return dict(index=index, dataset=DATASET, split=split, filename=str(row[0]), caption=str(row[3]),
                input_phrase=phrase, query=prompt, width=width, height=height,
                output_tokens=(result.get('usage') or {}).get('completion_tokens'), **result)


def attach_metric(result, row):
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
    accepted, warmup, test, history = load_plan()
    print(f'Preflight: GroundingPI RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; BF16/SDPA/non-thinking; fixed GMAC sample=test index0', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT/'runs/efficiency_rgb/groundingpi').resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError(f'Output must be a fresh run directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'protocol.json', dict(
        method='GroundingPI-4B', modality='RGB', accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha(SAVED_RGB/'protocol.json'), accepted_inference_protocol=accepted,
        environment=packages, native_engine='original vendor/GroundingPI/infer/serve_vlm.py Engine.complete',
        execution='single Python process and one native Engine/model load; 20 warmups; full FLIR/test timing; same Engine fixed index0 profile; no extra warmup/reload',
        measurement_boundary='image file read and client base64 encoding before timing; native request decode, preprocessing, tokenization, GPU H2D, model generation and official response parsing inside timing; CUDA synchronized; no HTTP transport',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first20 FLIR/train requests whose image filename is absent from all FLIR/test rows',
        gmac_policy='one fixed FLIR/test index0 request; partial supported matrix/convolution counters; 1GMAC=1e9 MAC; 1MAC=2FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        source_sha256={str(path.relative_to(ROOT)):sha(path) for path in (
            Path(__file__), ROOT/'scripts/custom_tasks/groundingpi_rgb_efficiency.sh',
            ROOT/'scripts/groundingpi_protocol.py', PI/'infer/serve_vlm.py')}))
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        from infer.serve_vlm import Engine
        from types import SimpleNamespace
        os.environ['IMAGE_MAX_TOKEN_NUM'] = '512'
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        settings = SimpleNamespace(model='weights/vlm', served_model_name='groundingpi', device='cuda:0',
            dtype='bfloat16', attn_implementation='sdpa', non_thinking=True, max_images=1,
            max_new_tokens=8192, temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
            stop=[], max_model_len=16384, max_request_bytes=32*1024*1024)
        started = time.perf_counter()
        engine = Engine(settings)
        engine.model.eval().requires_grad_(False)
        torch.cuda.synchronize(device)
        unique = {id(p): p for p in engine.model.parameters()}
        parameter_count = sum(p.numel() for p in unique.values())
        runtime = dict(pid=os.getpid(), engine_instance_id=id(engine), model_instance_id=id(engine.model),
                       model_load_count=1, parameter_count=parameter_count,
                       parameter_count_b=parameter_count/1e9,
                       parameter_scope='all loaded model parameters, including components not activated by single-image RGB')
        atomic_json(output/'runtime.json', dict(**runtime, loading_seconds=time.perf_counter()-started,
            service_contract=engine.info, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
            loading_info='native service loader exposes no output_loading_info; accepted checkpoint manifest verified'))
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        started = time.perf_counter()
        with (output/'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, row) in enumerate(warmup, 1):
                result = run_one(engine, row, index, 'train', device)
                torch.cuda.synchronize(device)
                attach_metric(result, row)
                stream.write(json.dumps(result, ensure_ascii=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == WARMUP:
                    print(f'warmup {done}/{WARMUP} elapsed={time.perf_counter()-started:.1f}s', flush=True)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        sampler.set_phase('measure')
        measured = []
        started = time.perf_counter()
        with (output/'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, row) in enumerate(test, 1):
                prepared = prepare_one(row)
                torch.cuda.synchronize(device)
                begin = time.perf_counter_ns()
                result = run_one(engine, row, index, 'test', device, prepared=prepared)
                torch.cuda.synchronize(device)
                result['request_seconds'] = (time.perf_counter_ns()-begin)/1e9
                attach_metric(result, row)
                measured.append(result)
                stream.write(json.dumps(result, ensure_ascii=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
                if done % 20 == 0 or done == REQUESTS:
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} Acc50={100*sum(r["iou"]>=.5 for r in measured)/done:.2f} '
                          f'Acc70={100*sum(r["iou"]>=.7 for r in measured)/done:.2f} '
                          f'invalid={sum(r["pred_xyxy"] is None for r in measured)} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        wall = time.perf_counter()-started
        sampler.set_phase('measure_finished'); sampler.stop()
        nvml = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(device), reserved_bytes=torch.cuda.max_memory_reserved(device))
        with (output/'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(row)+'\n' for row in sampler.samples); stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed=True
        summary = timing_summary(measured)
        summary.update(**runtime, wall_seconds=wall, pytorch_peak_memory=peaks, nvml=nvml,
                       complete_formal_result=not nvml['sampling_errors'],
                       diff_against_retained_rgb={key:[i for i,(new,old) in enumerate(zip(measured,history)) if new.get(key)!=old.get(key)]
                           for key in ('query','raw_answer','normalized_box','pred_xyxy')})
        atomic_json(output/'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage='profile'; profile_index, profile_row=test[0]
        validate_profile_sample(dict(index=profile_index, filename=str(profile_row[0]), caption=str(profile_row[3]), split='test'))
        profile=run_one(engine,profile_row,profile_index,'test',device,
                        prepared=prepare_one(profile_row),profile=True)
        attach_metric(profile, profile_row)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE, timing_prediction_equal={key:profile.get(key)==measured[0].get(key)
            for key in ('query','raw_answer','normalized_box','pred_xyxy','output_tokens')})
        profile_for_summary = dict(profile)
        profile_for_summary['status'] = profile['status']
        profile_for_summary['gmacs'] = profile['gmacs']
        compute=single_sample_summary([profile_for_summary])
        compute.update(**profile)
        atomic_json(output/'profile_summary.json', compute)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output/f'{stage}_failure.json', dict(error=repr(error),traceback=traceback.format_exc(),complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__':
    main()
