#!/usr/bin/env python3
"""One-process official Moondream3.1 RGB efficiency run on FLIR/test."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
HISTORY = ROOT / 'runs/custom_official_rgb/moondream31/full'
ACCEPTED = ROOT / 'configs/efficiency/moondream31.json'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}

sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def read_jsonl(path):
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete JSONL row: {path}')
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f'Expected JSON objects in {path}')
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_plan():
    import torch
    from datasets.rgbt_grounding import split_path
    from evaluate_youtuvl_zenith import resolve_image
    from moondream31_runtime_zenith import CONFIG, CONFIG_PATH, parse_response, sample_seed, sha256, verify
    from verify_mllm_zero_shot import box_iou_float32

    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(
        HISTORY, ACCEPTED,
        fields=('repo', 'revision', 'integrity', 'modality', 'configuration',
                'configuration_sha256', 'task_interface', 'selection', 'metric',
                'seed', 'versions', 'source_sha256', 'official_wheels_sha256',
                'annotations', 'limit', 'num_shards', 'shard_id'),
    )
    if accepted.get('modality') != 'original-resolution RGB plus complete original expression':
        raise ValueError('Accepted Moondream protocol is not original RGB input')
    if accepted['configuration'] != CONFIG or sha256(CONFIG_PATH) != accepted['configuration_sha256']:
        raise ValueError('Moondream Photon configuration differs from accepted RGB')
    runtime = {name: importlib.metadata.version(name) for name in
               ('torch', 'moondream', 'kestrel', 'kestrel-native', 'kestrel-kernels', 'tokenizers', 'Pillow')}
    if runtime != accepted['versions']:
        raise ValueError(f'Moondream runtime differs from accepted RGB: {runtime}')
    runtime_info = dict(python=sys.executable, python_version=sys.version, packages=runtime,
                        torch=torch.__version__, cuda=torch.version.cuda,
                        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if torch.__version__.split('+')[0] != runtime['torch']:
        raise ValueError(f'Moondream Torch metadata mismatch: {torch.__version__} vs {runtime["torch"]}')

    checkpoint = ROOT / 'checkpoints/moondream3.1-9b-a2b'
    verified = verify(checkpoint, ROOT)
    if verified != accepted['integrity']:
        raise ValueError('Moondream checkpoint/tokenizer integrity differs from accepted RGB')
    source_paths = {
        'evaluate_moondream31_zenith.py': ROOT / 'scripts/evaluate_moondream31_zenith.py',
        'moondream31_runtime_zenith.py': ROOT / 'scripts/moondream31_runtime_zenith.py',
        'moondream31_bootstrap_zenith.py': ROOT / 'scripts/moondream31_bootstrap_zenith.py',
        'evaluate_youtuvl_zenith.py': ROOT / 'scripts/evaluate_youtuvl_zenith.py',
        'rexseek_resume.py': ROOT / 'scripts/rexseek_resume.py',
        'verify_mllm_zero_shot.py': ROOT / 'scripts/verify_mllm_zero_shot.py',
    }
    for name, path in source_paths.items():
        if sha256(path) != accepted['source_sha256'][name]:
            raise ValueError(f'Accepted Moondream RGB source changed: {name}')
    wheel_dir = ROOT / '.cache/moondream31/wheels'
    wheel_hashes = {path.name: sha256(path) for path in sorted(wheel_dir.glob('*.whl'))}
    if wheel_hashes != accepted['official_wheels_sha256']:
        raise ValueError('Official Moondream Photon wheel hashes differ from accepted RGB')

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    annotation_hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in annotation_hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'Moondream FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} Moondream FLIR/test rows, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty Moondream expression at FLIR record {index}')
        resolve_image(DATA / 'image_data', record[0])

    rows = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(rows) != REQUESTS:
        raise ValueError(f'Accepted Moondream RGB history incomplete: {len(rows)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, rows)):
        gt = [int(record[2][0]), int(record[2][1]),
              int(record[2][0]) + int(record[2][2]), int(record[2][1]) + int(record[2][3])]
        seed = sample_seed(DATASET, 'test', index, record[0], str(record[3]))
        parsed = parse_response(row.get('response', {}), row.get('width'), row.get('height'))
        expected_iou = box_iou_float32(parsed['pred_xyxy'], gt) if parsed['pred_xyxy'] else 0.0
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt
                or row.get('seed') != seed or row.get('pred_xyxy') != parsed['pred_xyxy']
                or row.get('candidate_boxes') != parsed['candidate_boxes']
                or abs(float(row.get('iou', -1)) - expected_iou) > 1e-5):
            raise ValueError(f'Accepted Moondream RGB history identity/parser mismatch at FLIR/test/{index}')
    return accepted, runtime_info, warmup, list(enumerate(test)), annotation_hashes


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


@contextmanager
def observe_photon_shapes(engine):
    """Observe the native worker during the fixed request, including graph replays."""
    shapes = dict(vision=[], projection=[], prefill=[], decode_batches=[])
    vision = engine._encode_native_vision_crops
    project = engine.encode_image
    prefill = engine._prefill_impl
    decode = engine.decode_with_slot

    def observe_vision(crops):
        result = vision(crops)
        shapes['vision'].append(dict(crops=list(crops.shape), output=list(result.shape)))
        return result

    def observe_projection(*args, **kwargs):
        result = project(*args, **kwargs)
        shapes['projection'].append(list(result.shape))
        return result

    def observe_prefill(inputs_embeds, *args, **kwargs):
        shapes['prefill'].append(list(inputs_embeds.shape))
        return prefill(inputs_embeds, *args, **kwargs)

    def observe_decode(slot, batch_size):
        shapes['decode_batches'].append(batch_size)
        return decode(slot, batch_size)

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, '_encode_native_vision_crops', observe_vision))
        stack.enter_context(patch.object(engine, 'encode_image', observe_projection))
        stack.enter_context(patch.object(engine, '_prefill_impl', observe_prefill))
        stack.enter_context(patch.object(engine, 'decode_with_slot', observe_decode))
        yield shapes


def photon_matrix_estimate(engine, shapes):
    """Logical linear-layer MACs from actual rows and weights of the pinned Photon model."""
    if any(len(shapes[key]) != 1 for key in ('vision', 'projection', 'prefill')):
        raise ValueError(f'Expected one uncached image and one prefill, got {shapes}')
    vision = engine.model.vision
    text = engine.model.text
    moe = engine.config.text.moe
    crops, patches, _ = shapes['vision'][0]['output']
    projected_rows, _ = shapes['projection'][0]
    batch, tokens, _ = shapes['prefill'][0]
    if batch != 1 or any(size != 1 for size in shapes['decode_batches']):
        raise ValueError('Expected single-request Photon execution')
    decode_rows = sum(shapes['decode_batches'])
    vision_rows = crops * patches
    text_rows = tokens + decode_rows

    def dense_weights(mlp):
        return mlp.fc1.weight.numel() + mlp.fc2.weight.numel()

    def attention_weights(attn):
        return attn.qkv.weight.numel() + attn.proj.weight.numel()

    # Photon vision.py pads patch rows to the stored patch projection width.
    macs = Counter(vision_patch=vision_rows * vision.patch_emb.weight.numel(),
                   image_projection=projected_rows * dense_weights(vision.proj_mlp))
    for block in vision.blocks:
        macs['vision_qkv_out'] += vision_rows * attention_weights(block.attn)
        macs['vision_mlp'] += vision_rows * dense_weights(block.mlp)
    for layer, block in enumerate(text.blocks):
        macs['text_qkv_out'] += text_rows * attention_weights(block.attn)
        macs['text_tau'] += text_rows * block.attn.tau['wqwv'].numel()
        if layer < moe.start_layer:
            macs['text_dense_mlp'] += text_rows * dense_weights(block.mlp)
        else:
            macs['router'] += text_rows * block.mlp.router.weight.numel()
            experts = block.mlp.mlp
            for bank in (experts.up_experts, experts.down_experts):
                if bank.weight.shape[0] != moe.num_experts:
                    raise ValueError('Unexpected Photon expert weight layout')
                per_expert = bank.weight.numel() // moe.num_experts
                macs['selected_experts'] += text_rows * moe.experts_per_token * per_expert
    # Photon applies the language head to the last prefill row and each decode row.
    macs['lm_head'] = (1 + decode_rows) * text.lm_head.weight.numel()
    return dict(method='Photon linear-layer shape estimate', shapes=shapes,
                vision_layers=len(vision.blocks), text_layers=len(text.blocks),
                moe_layers=len(text.blocks) - moe.start_layer, experts_per_token=moe.experts_per_token,
                macs_by_component=dict(macs), partial_gmacs=sum(macs.values()) / 1e9,
                excluded=['attention score and value products', 'spatial heads',
                          'elementwise operations', 'kernel padding beyond logical rows'])


def request(runtime, record, index, device, timed=False, profile=False, split='test'):
    import torch
    from evaluate_youtuvl_zenith import gt_box
    from evaluate_youtuvl_zenith import resolve_image
    from moondream31_runtime_zenith import sample_seed
    from verify_mllm_zero_shot import box_iou_float32
    image_path = resolve_image(DATA / 'image_data', record[0])
    seed = sample_seed(DATASET, split, index, record[0], str(record[3]))
    started = time.perf_counter_ns() if timed else None
    if profile:
        engine = runtime.model._engine.runtime
        with observe_photon_shapes(engine) as shapes:
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    with_flops=True, record_shapes=False, profile_memory=False) as trace:
                result = runtime(image_path, str(record[3]), seed)
                torch.cuda.synchronize(device)
        profile_fields = count_profile_ops(trace)
        # Keep the shape estimate separate from the original ATen counter.
        profile_fields['matrix_estimate'] = photon_matrix_estimate(engine, shapes)
    else:
        result = runtime(image_path, str(record[3]), seed)
        torch.cuda.synchronize(device)
        profile_fields = {}
    gt = gt_box(record)
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               gt_xyxy=gt, iou=box_iou_float32(result['pred_xyxy'], gt)
               if result['pred_xyxy'] is not None else 0.0,
               invalid=result['pred_xyxy'] is None, **result)
    row.update(profile_fields)
    if timed:
        row['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    accepted, runtime_environment, warmup, test, annotation_hashes = load_plan()
    print(f'Preflight: Moondream3.1 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native Photon detect defaults/original RGB; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    if args.smoke_only:
        from moondream31_runtime_zenith import Runtime
        runtime = Runtime(ROOT / 'checkpoints/moondream3.1-9b-a2b', device)
        row = request(runtime, test[0][1], 0, device)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"objects={len(row['candidate_boxes'])}; box={row['pred_xyxy']}; seed={row['seed']}", flush=True)
        runtime.close()
        return

    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/moondream31').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/moondream31_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/moondream31_runtime_zenith.py', ROOT / 'scripts/moondream31_bootstrap_zenith.py',
                    ROOT / 'scripts/evaluate_moondream31_zenith.py', ROOT / 'scripts/evaluate_youtuvl_zenith.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='Moondream3.1-9B-A2B (official Photon detect)', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        environment=runtime_environment,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one Photon model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; '
                  'reuse same model for fixed FLIR/test index0 GMACs; no reload or extra warmup',
        measurement_boundary='official RGB path: original PIL RGB, complete original expression, native Photon '
                             'detect defaults and dynamic crops; no external prompt/image resize; synchronized request wall time',
        model_configuration=accepted['configuration'], preprocessing=accepted['configuration']['preprocessing'],
        interface=accepted['task_interface'], selection=accepted['selection'],
        seed=accepted['seed'], warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: annotation_hashes}, accepted_model_protocol=accepted))

    from moondream31_runtime_zenith import Runtime
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = Runtime(ROOT / 'checkpoints/moondream3.1-9b-a2b', device)
        torch.cuda.synchronize(device)
        underlying = runtime.model._engine.runtime.model
        try:
            parameter_count = sum(parameter.numel() for parameter in underlying.parameters())
            parameter_count_status = 'counted from native Photon model module'
        except (AttributeError, TypeError):
            parameter_count = None
            parameter_count_status = 'native Photon module does not expose parameter iteration'
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.model), model_load_count=1,
                            parameter_count=parameter_count,
                            parameter_count_b=parameter_count / 1e9 if parameter_count is not None else None,
                            parameter_count_status=parameter_count_status,
                            model_class=type(underlying).__name__, dtype=str(runtime.model._engine.runtime.dtype),
                            loading_info=runtime.loading, gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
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
        request_allocated = [row['sample_peak_allocated_bytes'] for row in measured]
        request_reserved = [row['sample_peak_reserved_bytes'] for row in measured]
        summary = timing_summary(measured)
        summary.update(**runtime_info, wall_seconds=wall,
                       pytorch_peak_memory=dict(
                           allocated_bytes=max(request_allocated, default=0),
                           reserved_bytes=max(request_reserved, default=0),
                           aggregation='maximum across native per-request peak counters'),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]),
                                     caption=str(record[3])))
        profile = request(runtime, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('response', 'pred_xyxy', 'seed')})
        profile_summary = single_sample_summary([profile])
        profile_summary.update(profile)
        atomic_json(output / 'profile_summary.json', profile_summary)
        print(f"Fixed-sample ATen GMACs={profile['gmacs']}, "
              f"Photon linear estimate={profile['matrix_estimate']['partial_gmacs']:.4f} GMACs "
              f"saved to {output}/profile_summary.json", flush=True)
        runtime.close()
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
