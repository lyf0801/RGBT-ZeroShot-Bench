#!/usr/bin/env python3
"""One-process OP-HRG RGB efficiency run on the complete FLIR/test split."""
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
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'),
                str(ROOT / 'vendor/op-hrg_zenith/evaluation')]

import torch

from datasets.rgbt_grounding import split_path
from evaluate_ophrg_zenith import REVISION, decode_boxes, gt_box
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
SPLIT_ROOT = DATA / 'ref_data_shuffled'
IMAGE_ROOT = Path(os.environ['OPHRG_EFFICIENCY_DATA_ROOT']) / 'rgbtvg/rgbtvg-images/all/rgb'
HISTORY = ROOT / 'runs/custom_official_rgb/ophrg/full'
ACCEPTED = ROOT / 'configs/efficiency/ophrg.json'
MODEL = ROOT / 'checkpoints/ophrg-qwen3vl4b'
PROMPT_PATH = ROOT / 'vendor/op-hrg_zenith/training/prompts/ophrg_prompt.txt'
PROMPT = PROMPT_PATH.read_text(encoding='utf-8')
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
OFFICIAL_COMMIT = 'eab9e30bb222a42e9a806177c1beb403a2e8b60c'
EXPECTED_VERSIONS = {'torch': '2.8.0', 'transformers': '4.57.1', 'flash-attn': '2.8.3',
                     'qwen-vl-utils': '0.0.14', 'accelerate': '1.10.1'}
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


def environment():
    expected_python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured OP-HRG Python: {expected_python}')
    actual = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    if actual != EXPECTED_VERSIONS or torch.__version__.split('+')[0] != EXPECTED_VERSIONS['torch']:
        raise ValueError(f'OP-HRG RGB environment differs: expected {EXPECTED_VERSIONS}, got {actual}; '
                         f'torch runtime={torch.__version__}')
    import transformers
    import flash_attn
    return dict(packages=actual, python=sys.executable, python_version=sys.version,
                torch=torch.__version__, torch_file=torch.__file__,
                transformers_file=transformers.__file__, flash_attn_file=flash_attn.__file__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def verify_assets(accepted):
    manifest_path = MODEL / 'integrity_verified.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest != accepted['checkpoint_integrity']:
        raise ValueError('OP-HRG checkpoint integrity manifest differs from accepted RGB')
    if manifest.get('repo') != 'ksmehrab/op-hrg-qwen3vl4b-instruct' or manifest.get('revision') != REVISION:
        raise ValueError('OP-HRG model repository/revision mismatch')
    for relative, digest in manifest['sha256'].items():
        path = MODEL / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'OP-HRG checkpoint SHA256 mismatch: {path}')
    for relative, digest in accepted['checkpoint_config_hashes'].items():
        path = MODEL / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'OP-HRG config/tokenizer hash mismatch: {path}')
    vendor = ROOT / 'vendor/op-hrg_zenith'
    for relative, digest in accepted['official_file_hashes'].items():
        if sha256(vendor / relative) != digest:
            raise ValueError(f'OP-HRG official source file changed: {relative}')
    commit = __import__('subprocess').check_output(
        ['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != OFFICIAL_COMMIT or accepted['official_source_commit'] != OFFICIAL_COMMIT:
        raise ValueError(f'OP-HRG official source commit mismatch: {commit}')


def validate_history(accepted, records):
    rows = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(rows) != REQUESTS:
        raise ValueError(f'Accepted OP-HRG RGB history incomplete: {len(rows)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(records, rows)):
        gt = gt_box(record)
        if any(row.get(key) != value for key, value in dict(
                index=index, filename=record[0], caption=str(record[3]), gt_xyxy=gt).items()):
            raise ValueError(f'Accepted OP-HRG RGB identity mismatch at FLIR/test/{index}')
        box = row.get('pred_xyxy')
        expected_iou = box_iou_float32(box, gt) if box is not None else 0.0
        if abs(float(row.get('iou', -1)) - expected_iou) > 1e-6:
            raise ValueError(f'Accepted OP-HRG RGB IoU mismatch at FLIR/test/{index}')
    return rows


def load_plan():
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    history_protocol = json.loads((HISTORY / 'protocol.json').read_text(encoding='utf-8'))
    if accepted != history_protocol:
        raise ValueError('Accepted OP-HRG RGB protocol differs from merged full-run protocol')
    if accepted.get('model') != 'ksmehrab/op-hrg-qwen3vl4b-instruct' or accepted.get('revision') != REVISION:
        raise ValueError('Accepted OP-HRG model identity mismatch')
    if accepted.get('input_modality') != 'RGB' or accepted.get('limit') is not None:
        raise ValueError('Accepted OP-HRG RGB history is not full RGB-only evaluation')
    if accepted.get('prompt') != PROMPT:
        raise ValueError('OP-HRG prompt differs from accepted RGB')
    expected_files = {
        'scripts/evaluate_ophrg_zenith.py': accepted['evaluator_sha256'],
    }
    for relative, digest in expected_files.items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f'Accepted OP-HRG source differs: {relative}')
    if accepted['runtime_versions'] != EXPECTED_VERSIONS:
        raise ValueError('OP-HRG dependency versions differ from accepted RGB')
    versions = environment()
    verify_assets(accepted)

    train_path = split_path(SPLIT_ROOT, DATASET, 'train')
    test_path = split_path(SPLIT_ROOT, DATASET, 'test')
    train_hash, test_hash = sha256(train_path), sha256(test_path)
    if (accepted['annotations'][f'{DATASET}/train'] != train_hash
            or accepted['annotations'][f'{DATASET}/test'] != test_hash):
        raise ValueError('OP-HRG FLIR train/test annotations differ from accepted RGB')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} OP-HRG FLIR/test records, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for _, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError('Empty OP-HRG FLIR expression')
        if not (IMAGE_ROOT / str(record[0])).is_file():
            raise FileNotFoundError(IMAGE_ROOT / str(record[0]))
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    history = validate_history(accepted, test)
    return accepted, versions, train_path, test_path, warmup, list(enumerate(test)), history


def load_runtime(device):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.cuda.set_device(device)
    torch.manual_seed(1234)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, device_map={'': str(device)},
        local_files_only=True, attn_implementation='flash_attention_2').eval()
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True, padding_side='left')
    return model, processor


def request(model, processor, record, index, device, split='test', timed=False, profile=False):
    image_path = IMAGE_ROOT / str(record[0])
    gt = gt_box(record)
    started = time.perf_counter_ns() if timed else None
    from PIL import Image

    def infer():
        with Image.open(image_path) as source:
            image = source.convert('RGB')
            width, height = image.size
            image = image.resize((1024, 1024), Image.Resampling.BILINEAR)
        phrase = ' '.join(str(record[3]).split())
        prompt = PROMPT.format(Question=phrase.lower().strip('.'))
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, padding=True, add_generation_prompt=True,
            return_dict=True, return_tensors='pt').to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=2048, use_cache=True)
        generated = output[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(generated, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0]
        prediction, parse_error = decode_boxes(response, width, height, phrase)
        return dict(width=width, height=height, prompt=prompt, response=response,
                    pred_xyxy=prediction, parse_error=parse_error,
                    image_grid_thw=inputs.image_grid_thw.detach().cpu().tolist(),
                    input_tokens=int(inputs.input_ids.shape[1]), generated_tokens=int(generated.shape[1]))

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
    prediction = result['pred_xyxy']
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]), gt_xyxy=gt)
    row.update(result)
    row.update(iou=box_iou_float32(prediction, gt) if prediction is not None else 0.0,
               invalid=prediction is None)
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
    accepted, versions, train_path, test_path, warmup, test, history = load_plan()
    print(f'Preflight: OP-HRG-Qwen3VL-4B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; official RGB resize1024/BF16/FA2/greedy2048; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'Expose exactly one GPU; visible device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/ophrg').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)

    source_paths = [Path(__file__), ROOT / 'scripts/ophrg_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/custom_tasks/ophrg_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/custom_tasks/common.sh', ROOT / 'scripts/evaluate_ophrg_zenith.py',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py',
                    ROOT / 'vendor/op-hrg_zenith/evaluation/eval_base.py',
                    ROOT / 'vendor/op-hrg_zenith/training/prompts/ophrg_prompt.txt']
    atomic_json(output / 'protocol.json', dict(
        method='OP-HRG-Qwen3VL-4B official RGB REC', modality='RGB',
        run_mode='smoke_only' if args.smoke_only else 'formal',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        accepted_rgb_evaluator_sha256=accepted['evaluator_sha256'],
        checkpoint_integrity=accepted['checkpoint_integrity'], checkpoint_config_hashes=accepted['checkpoint_config_hashes'],
        official_file_hashes=accepted['official_file_hashes'], official_source_commit=accepted['official_source_commit'],
        environment=versions, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        execution='one original OP-HRG BF16 model/processor load; 20 image-disjoint FLIR/train warmups; '
                  'all FLIR/test requests timed and saved; reuse same model for fixed FLIR/test index0 GMAC profile; '
                  'no reload, reseeding, or extra warmup',
        measurement_boundary='same original RGB request path: read RGB, official BILINEAR resize to1024x1024, '
                             'full official prompt normalization, processor, H2D, greedy2048 generation and official '
                             'final-box decode; CUDA synchronized; IoU and writes excluded',
        input_modality=accepted['input_modality'], preprocessing=accepted['preprocessing'],
        prompt=PROMPT, output_protocol=accepted['output'], precision=accepted['precision'],
        generation=accepted['generation'], invalid_policy=accepted['invalid_policy'],
        seed_policy='torch.manual_seed(1234) once before model load, as original single worker; greedy generation',
        warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train expressions whose RGB image is absent from complete FLIR/test',
        batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: {'train': sha256(train_path), 'test': sha256(test_path)}}))

    if args.smoke_only:
        model = processor = sampler = None
        sampler_closed = False
        try:
            sampler = NvmlSampler()
            sampler.start()
            sampler.set_phase('smoke_load')
            torch.manual_seed(1234)
            model, processor = load_runtime(device)
            torch.cuda.synchronize(device)
            sampler.set_phase('smoke_inference')
            first = request(model, processor, test[0][1], 0, device)
            profile = request(model, processor, test[0][1], 0, device, profile=True)
            profile_summary = single_sample_summary([profile])
            sampler.stop()
            nvml = sampler.summary()
            sampler.close()
            sampler_closed = True
            result = dict(gpu=torch.cuda.get_device_name(0), model_class=type(model).__name__,
                          parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                          dtype=str(model.dtype), attention=model.config._attn_implementation,
                          first_request_valid=not first['invalid'], first_request_pred_xyxy=first['pred_xyxy'],
                          matches_accepted_rgb=(first['pred_xyxy'] == history[0].get('pred_xyxy')
                                                and first['response'] == history[0].get('response')),
                          profile_success=profile_summary['successfully_traced'], profile_gmacs=profile.get('gmacs'),
                          nvml=nvml)
            atomic_json(output / 'smoke_summary.json', result)
            print(f"OP-HRG GPU smoke passed: {result['gpu']}; model={result['model_class']}; "
                  f"dtype={result['dtype']}; attention={result['attention']}; "
                  f"valid_box={result['first_request_valid']}; "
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
    model = processor = None
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        torch.manual_seed(1234)
        model, processor = load_runtime(device)
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='native model.parameters() count', model_class=type(model).__name__,
                            model_dtype=str(model.dtype), attention=model.config._attn_implementation,
                            checkpoint_integrity=accepted['checkpoint_integrity'], gpu=torch.cuda.get_device_name(0),
                            gpu_uuid=sampler.uuid, load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime_info)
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
        profile = request(model, processor, record, index, device, profile=True)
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
