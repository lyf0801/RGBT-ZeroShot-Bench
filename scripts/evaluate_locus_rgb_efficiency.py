#!/usr/bin/env python3
"""Single-process LOCUS-2B RGB efficiency measurement on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
LOCUS_CHECKPOINT = ROOT / 'checkpoints/locus-2b'
BASE_CHECKPOINT = ROOT / 'checkpoints/locus-qwen3vl-2b-base'
VENDOR = ROOT / 'vendor/LOCUS_zenith'
HISTORY = ROOT / 'runs/custom_official_rgb/locus/full'
ACCEPTED = ROOT / 'configs/efficiency/locus.json'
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
        target = os.readlink(path)
        if Path(target).is_file():
            return Path(target)
        prefix = '../../'
        if target.startswith(prefix):
            relative = target[len(prefix):]
            relocated = ROOT.parents[1] / relative
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def check_environment():
    python = ROOT.parents[1] / 'miniconda3/envs/GroundingAnything/bin/python3.12'
    if Path(sys.executable).resolve() != python.resolve():
        raise ValueError(f'Use the LOCUS RGB interpreter: {python}')
    expected = json.loads(ACCEPTED.read_text(encoding='utf-8'))['runtime_versions']
    actual = {name: importlib.metadata.version(name)
              for name in ('torch', 'transformers', 'peft', 'huggingface-hub')}
    if actual != expected:
        raise ValueError(f'LOCUS runtime differs from accepted RGB: expected {expected}, got {actual}')
    import torch
    if torch.__version__.split('+')[0] != expected['torch']:
        raise ValueError(f'LOCUS torch runtime mismatch: {torch.__version__}')
    return dict(python=sys.executable, python_version=sys.version, packages=actual,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def verify_checkpoints(accepted):
    for folder, key in ((LOCUS_CHECKPOINT, 'MTalha2001/LOCUS-2B'),
                        (BASE_CHECKPOINT, 'Qwen/Qwen3-VL-2B-Instruct')):
        manifest_path = folder / 'integrity_verified.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest != accepted['checkpoints'][key]:
            raise ValueError(f'LOCUS checkpoint manifest differs from accepted RGB: {key}')
        for name, digest in manifest['sha256'].items():
            path = folder / name
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f'LOCUS checkpoint SHA256 mismatch: {path}')


def verify_official_source(accepted):
    commit = subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != accepted['official_source_commit']:
        raise ValueError(f'LOCUS source commit mismatch: expected {accepted["official_source_commit"]}, got {commit}')
    actual = {str(path.relative_to(VENDOR)): sha256(path)
              for path in (VENDOR / 'locus').rglob('*.py')}
    if actual != accepted['official_file_hashes']:
        raise ValueError('LOCUS author source hashes differ from accepted RGB protocol')


def load_plan(torch):
    accepted = json.loads(ACCEPTED.read_text(encoding='utf-8'))
    if sha256(HISTORY / 'protocol.json') != sha256(ACCEPTED):
        raise ValueError('LOCUS full RGB protocol differs from the accepted efficiency protocol')
    if (accepted.get('input_modality') != 'RGB'
            or accepted.get('inference') != dict(accept=1.0, verify=True, max_passes=8,
                                                  allow_none=True, graphs=False)
            or accepted.get('precision') != 'BF16 Qwen3-VL backbone/autocast; native LOCUS box head'):
        raise ValueError('LOCUS RGB inference settings differ from the accepted protocol')
    check_env = check_environment()
    verify_checkpoints(accepted)
    verify_official_source(accepted)

    train_path = ANNOTATIONS / DATASET / f'{DATASET}_train.pth'
    test_path = ANNOTATIONS / DATASET / f'{DATASET}_test.pth'
    ann_hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in ann_hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'LOCUS FLIR/{split} annotation hash differs from accepted RGB')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} LOCUS FLIR/test rows, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty LOCUS expression at FLIR record {index}')
        resolve_rgb(record[0])

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted LOCUS RGB history incomplete: {len(history)}/{REQUESTS}')
    from verify_mllm_zero_shot import box_iou_float32
    for index, (record, row) in enumerate(zip(test, history)):
        gt = gt_box(record)
        expected_iou = box_iou_float32(row.get('pred_xyxy'), gt) if row.get('pred_xyxy') else 0.0
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt
                or row.get('iou') != expected_iou):
            raise ValueError(f'Accepted LOCUS RGB history identity/IoU mismatch at FLIR/test/{index}')
    return accepted, check_env, train_path, test_path, warmup, list(enumerate(test)), ann_hashes


def load_native():
    sys.path.insert(0, str(VENDOR))
    from locus.hub import from_pretrained, ground
    from locus.models.backbone.adapters import BACKBONES
    BACKBONES['qwen3-vl-2b'] = str(BASE_CHECKPOINT)
    model = from_pretrained(LOCUS_CHECKPOINT, device='cuda:0', graphs=False)
    if model.graph is not None or model.pgraph is not None or model.fast is not None:
        raise ValueError('LOCUS must use accepted eager graphs=False inference')
    model.eval()
    return model, ground


def request(model, ground, record, index, device, box_iou_float32,
            timed=False, profile=False, split='test'):
    image_path = resolve_rgb(record[0])
    gt = gt_box(record)
    started = time.perf_counter_ns() if timed else None
    from PIL import Image
    with Image.open(image_path) as stream:
        image = stream.convert('RGB')
    if profile:
        import torch
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            with torch.inference_mode():
                response = ground(model, image, [str(record[3])], accept=1.0,
                                  verify=True, max_passes=8)[0]
            torch.cuda.synchronize(device)
        profile_data = count_profile_ops(trace)
    else:
        import torch
        with torch.inference_mode():
            response = ground(model, image, [str(record[3])], accept=1.0,
                              verify=True, max_passes=8)[0]
        torch.cuda.synchronize(device)
        profile_data = {}
    width, height = image.size
    from evaluate_locus_zenith import parse_result
    pred, error = parse_result(response, width, height)
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               width=width, height=height, response=response, pred_xyxy=pred,
               parse_error=error, gt_xyxy=gt,
               iou=box_iou_float32(pred, gt) if pred else 0.0, invalid=pred is None)
    row.update(profile_data)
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
    accepted, environment, train_path, test_path, warmup, test, ann_hashes = load_plan(torch)
    print(f'Preflight: LOCUS-2B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native accept1/verify/max_passes8/graphsFalse/BF16; fixed GMAC sample=test index0',
          flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')

    from verify_mllm_zero_shot import box_iou_float32
    device = torch.device('cuda:0')
    if args.smoke_only:
        model, ground = load_native()
        row = request(model, ground, test[0][1], 0, device, box_iou_float32)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"passes={row['response'].get('passes')}; box={row['pred_xyxy']}; "
              f"no_target={row['response'].get('no_target')}", flush=True)
        return

    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/locus').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/locus_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/locus_rgbt_bootstrap.py', ROOT / 'scripts/evaluate_locus_zenith.py',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='LOCUS-2B native draft-and-verify RGB', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        environment=environment,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one native LOCUS model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; '
                  'reuse same model for fixed FLIR/test index0 GMACs; no reload or extra warmup',
        measurement_boundary='full native RGB request including image read/decode, official Qwen3-VL processor, '
                             'BF16 backbone autocast, LOCUS draft-and-verify, box parsing and CUDA synchronization; '
                             'IoU and output writes excluded',
        inference=accepted['inference'], precision=accepted['precision'],
        preprocessing=accepted['preprocessing'], warmup_count=WARMUP, test_count=REQUESTS,
        batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: ann_hashes}, accepted_model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        model, ground = load_native()
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        runtime = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                       parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                       parameter_scope='LOCUS release and Qwen3-VL base model; unique parameters',
                       model_class=type(model).__name__, model_dtype=str(next(model.parameters()).dtype),
                       gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                       load_seconds=time.perf_counter() - load_started)
        atomic_json(output / 'runtime.json', runtime)
        torch.cuda.reset_peak_memory_stats(device)

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(warmup, 1):
                row = request(model, ground, record, index, device, box_iou_float32, split='train')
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
                row = request(model, ground, record, index, device, box_iou_float32, timed=True)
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
        profile = request(model, ground, record, index, device, box_iou_float32, profile=True)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False)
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
