#!/usr/bin/env python3
"""One-process MiniGPT-v2 RGB efficiency run on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
STAGE3 = ROOT / 'checkpoints/minigpt-v2/checkpoint_stage3.pth'
LLAMA = ROOT / 'checkpoints/llama2-7b-chat'
EVA = ROOT / 'checkpoints/groundinggpt-aux/eva_vit_g.pth'
VENDOR = ROOT / 'vendor/MiniGPT-4'
HISTORY = ROOT / 'runs/custom_official_rgb/minigptv2/full'
ACCEPTED = ROOT / 'configs/efficiency/minigptv2.json'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
SOURCE_COMMIT = 'd94738a7626ec43eba6c2cddf3cd2043f1a9689a'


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


def ground_truth(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def parse_box(answer, width, height):
    answer = str(answer).replace('<unk>', '').replace(' ', '').strip()
    match = re.match(r'\{<(\d{1,3})><(\d{1,3})><(\d{1,3})><(\d{1,3})>\}', answer)
    if match is None:
        return None
    coordinates = [int(value) for value in match.groups()]
    if (any(value > 100 for value in coordinates)
            or coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]):
        return None
    return [coordinates[0] * width / 100, coordinates[1] * height / 100,
            coordinates[2] * width / 100, coordinates[3] * height / 100]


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
    expected_python = ROOT.parents[1] / 'miniconda3/envs/pytorch2.3.1/bin/python3.10'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured MiniGPT-v2 Python: {expected_python}')
    packages = {name: importlib.metadata.version(name)
                for name in ('torch', 'transformers', 'tokenizers', 'accelerate', 'timm')}
    if torch.__version__ != packages['torch']:
        raise ValueError(f'MiniGPT-v2 Torch metadata mismatch: {torch.__version__} vs {packages["torch"]}')
    return dict(python=sys.executable, python_version=sys.version, packages=packages,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan(torch):
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    saved = json.loads((HISTORY / 'protocol.json').read_text(encoding='utf-8'))
    for key in ('model', 'source_commit', 'checkpoint_sha256', 'base_model_integrity',
                'input_size', 'input_modality', 'low_resource', 'generation', 'prompt',
                'coordinate_grid', 'iou', 'invalid_policy', 'limit', 'annotations'):
        if saved.get(key) != accepted.get(key):
            raise ValueError(f'Accepted MiniGPT-v2 RGB history differs from efficiency protocol: {key}')
    if (accepted.get('input_modality') != 'RGB' or accepted.get('limit') is not None
            or accepted.get('input_size') != [448, 448]
            or accepted.get('generation') != dict(max_new_tokens=20, do_sample=False, num_beams=1)):
        raise ValueError('Accepted MiniGPT-v2 RGB settings differ')
    runtime = environment()
    if sha256(STAGE3) != accepted['checkpoint_sha256']:
        raise ValueError('MiniGPT-v2 stage3 checkpoint SHA256 mismatch')
    llama_integrity = json.loads((LLAMA / 'integrity_verified.json').read_text(encoding='utf-8'))
    if llama_integrity != accepted['base_model_integrity']:
        raise ValueError('Llama-2 base checkpoint manifest differs from accepted RGB')
    for name, digest in llama_integrity['sha256'].items():
        if sha256(LLAMA / name) != digest:
            raise ValueError(f'Llama-2 checkpoint SHA256 mismatch: {name}')
    commit = subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != SOURCE_COMMIT or commit != accepted['source_commit']:
        raise ValueError(f'MiniGPT-v2 official source commit mismatch: {commit}')
    if not EVA.is_file():
        raise FileNotFoundError(EVA)

    from datasets.rgbt_grounding import split_path
    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'MiniGPT-v2 FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} MiniGPT-v2 FLIR/test records, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty MiniGPT-v2 expression at FLIR record {index}')
        resolve_rgb(record[0])

    from verify_mllm_zero_shot import box_iou_float32
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted MiniGPT-v2 RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        gt = ground_truth(record)
        parsed = parse_box(row.get('response', ''), row.get('width'), row.get('height'))
        expected_prompt = f'[refer] give me the location of {record[3]}'
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt
                or row.get('pred_xyxy') != parsed or row.get('prompt') !=
                f'<s>[INST] <Img><ImageHere></Img> {expected_prompt} [/INST]'
                or abs(float(row.get('iou', -1)) -
                       (box_iou_float32(parsed, gt) if parsed is not None else 0.0)) > 1e-5):
            raise ValueError(f'Accepted MiniGPT-v2 RGB history identity/parser mismatch at FLIR/test/{index}')
    return accepted, runtime, train_path, test_path, warmup, list(enumerate(test)), hashes


def build_runtime(device):
    import torch
    from minigpt4.conversation.conversation import CONV_VISION_minigptv2
    from minigpt4.models.minigpt_v2 import MiniGPTv2
    from minigpt4.processors.blip_processors import Blip2ImageEvalProcessor
    torch.manual_seed(0)
    model = MiniGPTv2(img_size=448, llama_model=str(LLAMA.resolve()), max_txt_len=500,
                      end_sym='</s>', low_resource=False, prompt_template='[INST] {} [/INST]',
                      lora_r=64, lora_alpha=16)
    checkpoint = torch.load(STAGE3, map_location='cpu', weights_only=False)['model']
    message = model.load_state_dict(checkpoint, strict=False)
    if message.unexpected_keys or any(key in message.missing_keys for key in checkpoint):
        raise RuntimeError(f'MiniGPT-v2 checkpoint loading mismatch: {message}')
    loaded_tensors = len(checkpoint)
    del checkpoint
    model = model.to(device).eval()
    processor = Blip2ImageEvalProcessor(image_size=448)
    return model, processor, CONV_VISION_minigptv2, dict(loaded_stage3_tensors=loaded_tensors,
                                  missing_frozen_base_keys=message.missing_keys,
                                  unexpected_keys=message.unexpected_keys)


def request(model, processor, record, index, device, timed=False, profile=False, split='test'):
    import torch
    from PIL import Image
    from verify_mllm_zero_shot import box_iou_float32
    image_path = resolve_rgb(record[0])
    gt = ground_truth(record)
    started = time.perf_counter_ns() if timed else None
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    width, height = image.size
    question = f'[refer] give me the location of {record[3]}'
    from minigpt4.conversation.conversation import CONV_VISION_minigptv2
    conv = CONV_VISION_minigptv2.copy()
    conv.system = ''
    conv.append_message(conv.roles[0], f'<Img><ImageHere></Img> {question}')
    conv.append_message(conv.roles[1], None)
    pixels = processor(image).unsqueeze(0).to(device)
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                response = model.generate(pixels, [conv.get_prompt()], max_new_tokens=20,
                                          do_sample=False, num_beams=1)[0]
            pred = parse_box(response, width, height)
            torch.cuda.synchronize(device)
        profile_fields = count_profile_ops(trace)
    else:
        with torch.inference_mode():
            response = model.generate(pixels, [conv.get_prompt()], max_new_tokens=20,
                                      do_sample=False, num_beams=1)[0]
        pred = parse_box(response, width, height)
        torch.cuda.synchronize(device)
        profile_fields = {}
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               width=width, height=height, prompt=conv.get_prompt(), response=response,
               pred_xyxy=pred, gt_xyxy=gt,
               iou=box_iou_float32(pred, gt) if pred is not None else 0.0,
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
    print(f'Preflight: MiniGPT-v2 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native EVA448/greedy20/one beam; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    if args.smoke_only:
        model, processor, conversation, loading = build_runtime(device)
        row = request(model, processor, test[0][1], 0, device)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"response={row['response']!r}; box={row['pred_xyxy']}", flush=True)
        return
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/minigptv2').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/minigptv2_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/evaluate_minigptv2.py', ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='MiniGPT-v2 stage3 (Llama-2-Chat-7B)', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        environment=runtime_environment,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one original MiniGPT-v2 model load; 20 image-disjoint FLIR/train warmups; '
                  'full FLIR/test timing; reuse the same model for fixed FLIR/test index0 GMACs; '
                  'no reload or extra warmup',
        measurement_boundary='original RGB path: image decode, original 448x448 Blip2ImageEvalProcessor, '
                             'native MiniGPT-v2 generate(max_new_tokens=20, do_sample=False, num_beams=1), '
                             'response parsing and CUDA synchronization; IoU and file writes excluded',
        preprocessing='original RGB -> Blip2ImageEvalProcessor(image_size=448)',
        prompt=accepted['prompt'], generation=accepted['generation'],
        input_size=accepted['input_size'], low_resource=accepted['low_resource'],
        seed_policy='single torch.manual_seed(0) before model initialization, as official RGB entry',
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
        model, processor, conversation, loading = build_runtime(device)
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                       parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                       parameter_scope='MiniGPT-v2 stage3 plus Llama-2 base parameters',
                       model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                       model_loading=loading, processor_class=type(processor).__name__,
                       gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                       load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, processor, record, index, device, split='train')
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
                row = request(model, processor, record, index, device, timed=True)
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
        profile = request(model, processor, record, index, device, profile=True)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'pred_xyxy')})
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
