#!/usr/bin/env python3
"""One-process WeDetect-Base-Uni + ObjEmbed RGB efficiency run on FLIR/test."""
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
HISTORY = ROOT / 'runs/custom_official_rgb/objembed/full'
ACCEPTED = ROOT / 'configs/efficiency/objembed.json'
CHECKPOINT = ROOT / 'checkpoints/objembed-4b'
PROPOSER = ROOT / 'checkpoints/wedetect-base-uni/wedetect_base_uni.pth'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
PROPOSER_SHA = 'e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82'
OFFICIAL_COMMIT = '9df13ff912bbb21ced3dcf46ee32e236ce1ae105'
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
    path = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb' / str(filename)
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


def verify_checkpoint(accepted):
    integrity = json.loads((CHECKPOINT / 'integrity_verified.json').read_text(encoding='utf-8'))
    if integrity != accepted['checkpoint_integrity']:
        raise ValueError('ObjEmbed checkpoint manifest differs from accepted RGB')
    for name, digest in integrity['sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'ObjEmbed checkpoint SHA256 mismatch: {path}')
    if sha256(PROPOSER) != PROPOSER_SHA or accepted['proposer_sha256'] != PROPOSER_SHA:
        raise ValueError('WeDetect-Base-Uni proposer checkpoint SHA256 mismatch')
    for name, digest in accepted['checkpoint_assets_sha256'].items():
        path = CHECKPOINT / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'ObjEmbed checkpoint asset hash mismatch: {name}')
    if accepted['official_code_revision'] != OFFICIAL_COMMIT:
        raise ValueError('Accepted official ObjEmbed revision differs')
    for relative, digest in accepted['source_sha256'].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Accepted ObjEmbed code hash differs: {relative}')


def load_plan(torch):
    from datasets.rgbt_grounding import split_path
    from objembed_protocol import validate_selection
    from verify_mllm_zero_shot import box_iou_float32
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(
        HISTORY, ACCEPTED,
        fields=('method', 'checkpoint_integrity', 'official_code_revision', 'proposer_sha256',
                'source_sha256', 'checkpoint_assets_sha256', 'runtime_versions', 'rgb_only',
                'target_dataset_training', 'record_limit', 'text_prompt', 'image_prompt',
                'preprocessing', 'proposals', 'precision', 'inference', 'metric'),
    )
    if accepted.get('record_limit') is not None or accepted.get('rgb_only') is not True:
        raise ValueError('Accepted ObjEmbed protocol is not full RGB-only zero-shot evaluation')
    runtime_versions = {name: importlib.metadata.version(name)
                        for name in ('torch', 'torchvision', 'transformers', 'timm', 'accelerate')}
    if runtime_versions != accepted['runtime_versions']:
        raise ValueError(f'ObjEmbed runtime differs from accepted RGB: {runtime_versions}')
    if torch.__version__.split('+')[0] != runtime_versions['torch']:
        raise ValueError(f'ObjEmbed Torch runtime differs: {torch.__version__}')
    verify_checkpoint(accepted)

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        if accepted['annotations'][DATASET][split] != digest:
            raise ValueError(f'ObjEmbed FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} ObjEmbed FLIR/test rows, got {len(test)}')
    test_images = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty ObjEmbed expression at FLIR record {index}')
        resolve_rgb(record[0])

    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted ObjEmbed RGB history incomplete: {len(history)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, history)):
        identity = dict(index=index, filename=record[0], caption=str(record[3]),
                        input_phrase=str(record[3]), gt_xyxy=gt_box(record))
        if any(row.get(key) != value for key, value in identity.items()):
            raise ValueError(f'Accepted ObjEmbed RGB identity mismatch at FLIR/test/{index}')
        parsed = validate_selection(row)
        if any(row.get(key) != value for key, value in parsed.items()):
            raise ValueError(f'Accepted ObjEmbed RGB selection mismatch at FLIR/test/{index}')
        iou = box_iou_float32(parsed['pred_xyxy'], identity['gt_xyxy']) if parsed['pred_xyxy'] is not None else 0.0
        if abs(float(row.get('iou', -1)) - iou) > 1e-5:
            raise ValueError(f'Accepted ObjEmbed RGB IoU mismatch at FLIR/test/{index}')
    return accepted, runtime_versions, warmup, list(enumerate(test)), hashes


def request(runtime, record, index, device, timed=False, profile=False, split='test'):
    import torch
    from PIL import Image
    from objembed_protocol import validate_selection
    from verify_mllm_zero_shot import box_iou_float32
    image_path = resolve_rgb(record[0])
    gt = gt_box(record)
    started = time.perf_counter_ns() if timed else None
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(image, str(record[0]), str(record[3]), image_path)
            torch.cuda.synchronize(device)
        profile_fields = count_profile_ops(trace)
    else:
        result = runtime(image, str(record[0]), str(record[3]), image_path)
        torch.cuda.synchronize(device)
        profile_fields = {}
    parsed = validate_selection(result)
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               input_phrase=str(record[3]), width=image.width, height=image.height,
               gt_xyxy=gt, **result, **parsed,
               iou=box_iou_float32(parsed['pred_xyxy'], gt) if parsed['pred_xyxy'] is not None else 0.0,
               invalid=parsed['pred_xyxy'] is None)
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
    accepted, versions, warmup, test, hashes = load_plan(torch)
    print(f'Preflight: WeDetect-Base-Uni + ObjEmbed-4B RGB FLIR/test={REQUESTS}; '
          f'image-disjoint train warmup={WARMUP}; batch=1; official top1/cache pipeline; '
          'fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/objembed').resolve()
    if args.smoke_only:
        output.mkdir(parents=True, exist_ok=True)
        from objembed_runtime import ObjEmbedRuntime
        import random
        import numpy as np
        random.seed(20); np.random.seed(20); torch.manual_seed(20); torch.cuda.manual_seed_all(20)
        runtime = ObjEmbedRuntime(CHECKPOINT, output, 'cuda:0')
        row = request(runtime, test[0][1], 0, device)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"proposals={len(row['candidate_boxes'])}; selected={row['selected_indices']}; "
              f"box={row['pred_xyxy']}; cache={output / 'image_embedding_cache'}", flush=True)
        return
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/objembed_rgb_efficiency_bootstrap.py',
                    ROOT / 'scripts/evaluate_objembed.py', ROOT / 'scripts/objembed_runtime.py',
                    ROOT / 'scripts/objembed_protocol.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='WeDetect-Base-Uni + ObjEmbed-4B', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        environment=versions,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one ObjEmbedRuntime load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; '
                  'fresh per-run image feature cache includes WeDetect proposals on first image use; '
                  'reuse same runtime for fixed test index0 GMACs, clearing that image cache before profile; '
                  'no model reload or extra warmup',
        measurement_boundary='full official pipeline request including disk cache lookup, Base-Uni proposal '
                             'generation when cache misses, official ObjEmbed image/object and text embedding, '
                             'native score composition/top1 selection, synchronized CUDA request wall time',
        accepted_method_protocol=accepted,
        warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request, force cache miss to count whole pipeline; supported '
                    'matrix/convolution operations only; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, accepted_model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    runtime = None
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        import random
        import numpy as np
        from objembed_runtime import ObjEmbedRuntime
        random.seed(20); np.random.seed(20); torch.manual_seed(20); torch.cuda.manual_seed_all(20)
        runtime = ObjEmbedRuntime(CHECKPOINT, output, 'cuda:0')
        torch.cuda.synchronize(device)
        model = runtime.model
        objembed_parameter_count = sum(parameter.numel() for parameter in model.parameters())
        proposer_parameter_count = sum(parameter.numel() for parameter in runtime.detector.parameters())
        parameter_count = objembed_parameter_count + proposer_parameter_count
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='combined WeDetect-Base-Uni proposer + ObjEmbed-4B parameters',
                            objembed_parameter_count=objembed_parameter_count,
                            proposer_parameter_count=proposer_parameter_count,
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
                row = request(runtime, record, index, device, split='train')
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
                row = request(runtime, record, index, device, timed=True)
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
        summary.update(**runtime_info, wall_seconds=wall,
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                reserved_bytes=torch.cuda.max_memory_reserved(device)),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        # Recompute only this cached image's vision/proposals so the profile covers a cache miss.
        import hashlib as _hashlib
        cache_key = _hashlib.sha256(str(record[0]).encode()).hexdigest()
        cache_file = output / 'image_embedding_cache' / f'{cache_key}.pt'
        if cache_file.exists():
            cache_file.unlink()
        profile = request(runtime, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('pred_xyxy', 'candidate_boxes', 'selected_indices')})
        profile_summary = single_sample_summary([profile])
        profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        print(f'Fixed-sample partial GMACs saved: {output}/profile_summary.json', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(error=repr(error),
                    traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if runtime is not None:
            del runtime
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()


if __name__ == '__main__':
    main()
