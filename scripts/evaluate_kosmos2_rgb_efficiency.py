#!/usr/bin/env python3
"""One-process Kosmos-2 RGB efficiency measurement using the accepted native REC path."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

import torch
import transformers
from PIL import Image

from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATA_ROOT = DATA / 'image_data'
CHECKPOINT = ROOT / 'checkpoints/kosmos-2'
HISTORY = ROOT / 'runs/custom_official_rgb/kosmos2/full'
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


def gt_box(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def resolve_rgb(filename):
    path = DATA_ROOT / 'rgbtvg/rgbtvg-images/all/rgb' / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        prefix = '../../'
        if target.startswith(prefix):
            relocated = Path(os.environ.get('ZENITH_HOME', str(ROOT.parents[1]))) / target[len(prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete prediction file: {path}')
    return [json.loads(line) for line in raw.splitlines()]


def select_entity(entities, phrase):
    target = ' '.join(phrase.lower().split()).strip(' .!?')
    ranked = []
    for entity in entities or []:
        label, _span, boxes = entity
        if not boxes:
            continue
        norm = ' '.join(str(label).lower().split()).strip(' .!?')
        if norm == target:
            score = 3
        elif target and (target in norm or norm in target):
            score = 2
        else:
            score = len(set(target.split()) & set(norm.split())) / max(len(target.split()), 1)
        ranked.append((score, boxes[0]))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    if ranked[0][0] < 0.5:
        return None
    x1, y1, x2, y2 = map(float, ranked[0][1])
    return [x1, y1, x2, y2]


def request(model, processor, index, record, device, timed=False, profile=False, split='test'):
    image_path = resolve_rgb(record[0])
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    phrase = ' '.join(str(record[3]).split())
    prompt = f'<grounding><phrase> {phrase}</phrase>'
    started = time.perf_counter_ns() if timed else None
    inputs = processor(text=prompt, images=image, return_tensors='pt')
    inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}
    if 'pixel_values' in inputs:
        inputs['pixel_values'] = inputs['pixel_values'].to(torch.float32)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
            torch.cuda.synchronize(device)
    else:
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
        torch.cuda.synchronize(device)
    raw = processor.batch_decode(output, skip_special_tokens=False)[0]
    parsed_text, entities = processor.post_process_generation(raw)
    norm_box = select_entity(entities, phrase)
    pred = None if norm_box is None else [norm_box[0] * width, norm_box[1] * height,
                                           norm_box[2] * width, norm_box[3] * height]
    gt = gt_box(record)
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               width=width, height=height, prompt=prompt, response=raw,
               parsed_text=parsed_text, entities=entities, pred_xyxy=pred, gt_xyxy=gt,
               iou=box_iou_float32(pred, gt) if pred else 0.0)
    if timed:
        row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    if profile:
        counted, other, omitted = {}, {}, {}
        for event in trace.key_averages():
            flops = int(event.flops or 0)
            if flops and event.key in MAC_OPERATORS:
                counted[event.key] = counted.get(event.key, 0) + flops
            elif flops:
                other[event.key] = other.get(event.key, 0) + flops
            else:
                omitted[event.key] = omitted.get(event.key, 0) + int(event.count)
        macs = sum(counted.values()) / 2
        row.update(status='partial' if macs else 'no_supported_mac_estimate',
                   gmacs=macs / 1e9 if macs else None,
                   gflops=2 * macs / 1e9 if macs else None,
                   counted_mac_operators=sorted(MAC_OPERATORS),
                   profiler_flops_by_operator=counted,
                   profiler_non_mac_flops_by_operator=other,
                   profiler_ops_without_flop_estimate=omitted)
    return row


def load_plan():
    accepted = json.loads((HISTORY / 'protocol.json').read_text())
    if transformers.__version__ != accepted['runtime']['transformers']:
        raise RuntimeError(f'Kosmos accepted Transformers version is {accepted["runtime"]["transformers"]}, got {transformers.__version__}')
    if torch.__version__ != accepted['runtime']['torch']:
        raise RuntimeError(f'Kosmos accepted Torch version is {accepted["runtime"]["torch"]}, got {torch.__version__}')
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text())
    if integrity != accepted['weight_integrity']:
        raise RuntimeError('Kosmos checkpoint integrity manifest differs from accepted RGB protocol')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f'Kosmos checkpoint SHA256 mismatch: {path}')
    train_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'train')
    test_path = split_path(DATA / 'ref_data_shuffled', DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    if hashes['train'] != accepted['annotations'][f'{DATASET}/train'] or hashes['test'] != accepted['annotations'][f'{DATASET}/test']:
        raise RuntimeError('FLIR annotations differ from accepted Kosmos RGB protocol')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise RuntimeError(f'Expected {REQUESTS} FLIR/test records, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train) if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise RuntimeError('Could not select image-disjoint warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty expression at record {index}')
        resolve_rgb(record[0])
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise RuntimeError(f'Accepted Kosmos RGB history incomplete: {len(history)}')
    for index, (record, row) in enumerate(zip(test, history)):
        if row.get('index') != index or row.get('filename') != record[0] or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt_box(record):
            raise RuntimeError(f'Accepted Kosmos identity mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]), caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    accepted, train_path, test_path, warmup, test, hashes = load_plan()
    print(f'Preflight: Kosmos-2 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          f'224x224/FP32/greedy128; fixed GMAC sample=test index0; transformers={transformers.__version__}', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/kosmos2').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'protocol.json', dict(
        method='Kosmos-2', modality='RGB', accepted_rgb_root=str(HISTORY),
        accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        execution='one model/processor load; 20 image-disjoint train warmups; full FLIR/test timing; same loaded model fixed test index0 profile; no reload or extra warmup',
        input_size='224x224', precision='FP32', prompt=accepted['prompt'], generation=accepted['generation'],
        output_policy=accepted['output_policy'], warmup_count=WARMUP, test_count=REQUESTS,
        batch_size=1, concurrency=1, nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        gmac_policy='fixed FLIR/test index0 only; supported profiler operators; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        annotations={DATASET: hashes}, runtime=accepted['runtime']))
    sampler = NvmlSampler(); sampler.start(); sampler_closed = False; stage = 'startup'
    try:
        sampler.set_phase('model_load'); started = time.perf_counter()
        from transformers import AutoModelForVision2Seq, AutoProcessor
        model = AutoModelForVision2Seq.from_pretrained(str(CHECKPOINT), torch_dtype=torch.float32,
                                                        low_cpu_mem_usage=True, local_files_only=True).to('cuda:0').eval()
        processor = AutoProcessor.from_pretrained(str(CHECKPOINT), local_files_only=True)
        torch.cuda.synchronize()
        params = sum(parameter.numel() for parameter in model.parameters())
        runtime = dict(model_load_count=1, parameter_count=params, parameter_count_b=params / 1e9,
                       model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                       load_seconds=time.perf_counter() - started, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid)
        atomic_json(output / 'runtime.json', runtime)
        device = torch.device('cuda:0')
        sampler.set_phase('warmup'); warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, processor, index, record, device, split='train')
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
                if done % WARMUP == 0:
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        stage = 'measure'; sampler.set_phase(stage); measured=[]; measure_started=time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(test, 1):
                row=request(model, processor, index, record, device, split='test', timed=True); measured.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n'); stream.flush()
                if done % 20 == 0 or done == REQUESTS:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/test {done}/{REQUESTS} Acc50={100*sum(r["iou"]>=.5 for r in measured)/done:.2f} Acc70={100*sum(r["iou"]>=.7 for r in measured)/done:.2f} invalid={sum(r["pred_xyxy"] is None for r in measured)} elapsed={time.perf_counter()-measure_started:.1f}s', flush=True)
        wall=time.perf_counter()-measure_started; sampler.set_phase('measure_finished'); sampler.stop(); nvml=sampler.summary()
        with (output/'measure_nvml_samples.jsonl').open('x') as stream:
            stream.writelines(json.dumps(row)+'\n' for row in sampler.samples); stream.flush(); os.fsync(stream.fileno())
        sampler.close(); sampler_closed=True
        summary=timing_summary(measured); summary.update(**runtime, wall_seconds=wall, pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved()),nvml=nvml,complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output/'measure_summary.json',summary); print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json',flush=True)
        stage='profile'; index,record=test[0]; profile=request(model,processor,index,record,device,split='test',profile=True); validate_profile_sample(dict(index=index,split='test',filename=str(record[0]),caption=str(record[3])))
        profile.update(**runtime,fixed_sample=PROFILE_SAMPLE,model_reused=True,model_reloaded=False,extra_warmup=False)
        computed=single_sample_summary([profile]); computed.update(profile); atomic_json(output/'profile_summary.json',computed); print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json',flush=True)
    except BaseException as error:
        atomic_json(output/f'{stage}_failure.json',dict(error=repr(error),complete_formal_result=False)); raise
    finally:
        if not sampler_closed:
            try: sampler.stop()
            finally: sampler.close()


if __name__ == '__main__': main()
