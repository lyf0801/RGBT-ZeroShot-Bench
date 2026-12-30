#!/usr/bin/env python3
"""One-process official NExT-Chat RGB efficiency run on FLIR/test."""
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
HISTORY = ROOT / 'runs/custom_official_rgb/nextchat/full'
ACCEPTED = ROOT / 'configs/efficiency/nextchat.json'
MODEL = ROOT / 'checkpoints/nextchat-7b-336'
CLIP = ROOT / 'checkpoints/clip-vit-large-patch14-336'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}
OFFICIAL_COMMIT = '1e6c20f7e88feea44985e6dacbddc3c4d5701e3e'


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


def resolve_rgb(data_root, filename):
    path = Path(data_root) / 'rgbtvg/rgbtvg-images/all/rgb' / str(filename)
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
        raise ValueError(f'Use the configured NExT-Chat Python: {expected_python}')
    packages = {name: importlib.metadata.version(name)
                for name in ('torch', 'transformers', 'mmengine', 'tokenizers')}
    if torch.__version__ != packages['torch'] or torch.__version__.split('+')[0] != '2.3.1':
        raise ValueError(f'Unexpected NExT-Chat Torch environment: {torch.__version__}')
    if packages['transformers'] != '4.31.0':
        raise ValueError(f'Unexpected NExT-Chat Transformers: {packages["transformers"]}')
    return dict(python=sys.executable, python_version=sys.version, packages=packages,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def load_plan(torch):
    from datasets.rgbt_grounding import split_path
    from nextchat_runtime import CLIP_REVISION, REPO_COMMIT, WEIGHT_REVISION
    from nextchat_rgbt_runtime import decode
    from verify_mllm_zero_shot import box_iou_float32

    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(
        HISTORY, ACCEPTED,
        fields=('model', 'weight_revision', 'clip', 'clip_revision', 'official_source_commit',
                'input_modality', 'input_size', 'precision', 'prompt', 'decoder', 'sam_checkpoint',
                'sam_role', 'annotations', 'limit', 'iou', 'invalid_policy'),
    )
    if (accepted['model'] != 'AoZhang/nextchat-7b-336'
            or accepted['weight_revision'] != WEIGHT_REVISION
            or accepted['clip_revision'] != CLIP_REVISION
            or accepted['official_source_commit'] != OFFICIAL_COMMIT
            or accepted['input_modality'] != 'RGB only'
            or accepted['limit'] is not None):
        raise ValueError('Accepted NExT-Chat RGB protocol identity/settings mismatch')
    runtime = environment()
    vendor = ROOT / 'vendor/NextChat'
    commit = subprocess.check_output(['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != OFFICIAL_COMMIT:
        raise ValueError(f'NExT-Chat official source commit mismatch: {commit}')
    manifests = {
        'model': json.loads((MODEL / 'integrity_verified.json').read_text(encoding='utf-8')),
        'clip': json.loads((CLIP / 'integrity_verified.json').read_text(encoding='utf-8')),
    }
    expected = {
        'model': ('AoZhang/nextchat-7b-336', WEIGHT_REVISION),
        'clip': ('openai/clip-vit-large-patch14-336', CLIP_REVISION),
    }
    for label, manifest in manifests.items():
        repo, revision = expected[label]
        if manifest.get('repo') != repo or manifest.get('revision') != revision:
            raise ValueError(f'Unexpected NExT-Chat {label} checkpoint identity')
        folder = MODEL if label == 'model' else CLIP
        for name, digest in manifest['sha256'].items():
            path = folder / name
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f'NExT-Chat {label} checkpoint SHA256 mismatch: {path}')
    sam = ROOT / 'checkpoints/sam/sam_vit_h_4b8939.pth'
    if not sam.is_file():
        raise FileNotFoundError(f'Required author-constructor SAM checkpoint not found: {sam}')
    if accepted['sam_checkpoint'] != 'checkpoints/sam/sam_vit_h_4b8939.pth':
        raise ValueError('Accepted NExT-Chat SAM checkpoint identity changed')

    if sha256(sam) != 'a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e':
        raise ValueError('NExT-Chat SAM file differs from the benchmark checkpoint')

    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'NExT-Chat FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} NExT-Chat FLIR/test rows, got {len(test)}')
    test_names = {str(record[0]) for record in test}
    warmup = [(index, record) for index, record in enumerate(train)
              if str(record[0]) not in test_names][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty NExT-Chat expression at FLIR record {index}')
        resolve_rgb(DATA / 'image_data', record[0])

    rows = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(rows) != REQUESTS:
        raise ValueError(f'Accepted NExT-Chat RGB history incomplete: {len(rows)}/{REQUESTS}')
    for index, (record, row) in enumerate(zip(test, rows)):
        gt = gt_box(record)
        raw = row.get('raw_normalized_xyxy')
        expected_box = decode(raw, row.get('width'), row.get('height'))['pred_xyxy'] if raw else None
        expected_iou = box_iou_float32(expected_box, gt) if expected_box is not None else 0.0
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3]) or row.get('gt_xyxy') != gt
                or row.get('pred_xyxy') != expected_box
                or abs(float(row.get('iou', -1)) - expected_iou) > 1e-5):
            raise ValueError(f'Accepted NExT-Chat RGB history identity/decoder mismatch at FLIR/test/{index}')
    return accepted, runtime, sam, warmup, list(enumerate(test)), hashes


def build_runtime(sam):
    from nextchat_runtime import NextChatRuntime
    return NextChatRuntime(MODEL, CLIP, sam)


def request(runtime, record, index, device, timed=False, profile=False, split='test'):
    import torch
    from evaluate_youtuvl_zenith import gt_box
    from verify_mllm_zero_shot import box_iou_float32
    from PIL import Image

    image_path = resolve_rgb(DATA / 'image_data', record[0])
    gt = gt_box(record)
    with Image.open(image_path) as source:
        width, height = source.convert('RGB').size
    # NativeRuntime accepts path + raw expression and makes its own author-native wrapper.
    started = time.perf_counter_ns() if timed else None
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            result = runtime(image_path, str(record[3]))
            torch.cuda.synchronize(device)
        profile_fields = count_profile_ops(trace)
    else:
        result = runtime(image_path, str(record[3]))
        torch.cuda.synchronize(device)
        profile_fields = {}
    pred = result['pred_xyxy']
    row = dict(index=index, split=split, filename=str(record[0]), caption=str(record[3]),
               gt_xyxy=gt)
    row.update(result)
    row.update(iou=box_iou_float32(pred, gt) if pred is not None else 0.0,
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
    accepted, runtime_environment, sam, warmup, test, hashes = load_plan(torch)
    print(f'Preflight: NExT-Chat-7B-336 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; native BF16/336/official generate_rec; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f'No CUDA device visible: CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}; '
                           f'device_count={torch.cuda.device_count()}')
    device = torch.device('cuda:0')
    if args.smoke_only:
        runtime = build_runtime(sam)
        row = request(runtime, test[0][1], 0, device)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; valid_box={not row['invalid']}; "
              f"raw_box={row['raw_normalized_xyxy']}; box={row['pred_xyxy']}", flush=True)
        return
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/nextchat').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
    from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/nextchat_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/nextchat_rgb_efficiency_bootstrap.py', ROOT / 'scripts/nextchat_runtime.py',
                    ROOT / 'scripts/evaluate_nextchat.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py',
                    ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='NExT-Chat-7B-336 official RGB REC', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        environment=runtime_environment,
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        execution='one official NextChatRuntime load; 20 image-disjoint FLIR/train warmups; '
                  'full FLIR/test timing; reuse same model for fixed FLIR/test index0 GMACs; '
                  'no reload or extra warmup',
        measurement_boundary='author inference path: image read/decode, fresh official interactive conversation, '
                             'Expand2square + CLIP336 processor, BF16 native generate_rec coordinate head and inverse '
                             'square-padding decoder; synchronized request wall time',
        prompt=accepted['prompt'], decoder=accepted['decoder'], input_size=accepted['input_size'],
        precision=accepted['precision'], sam_checkpoint_relative='checkpoints/sam/sam_vit_h_4b8939.pth',
        warmup_count=WARMUP, test_count=REQUESTS,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        seed_policy='native RGB NextChatRuntime has no per-sample reseed; preserve one model/load RNG stream',
        batch_size=1, concurrency=1,
        gmac_policy='one fixed FLIR/test index0 request after timing; supported matrix/convolution operations only; '
                    '1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}, accepted_model_protocol=accepted))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    runtime = None
    try:
        sampler.start()
        load_started = time.perf_counter()
        runtime = build_runtime(sam)
        torch.cuda.synchronize(device)
        parameter_count = sum(parameter.numel() for parameter in runtime.model.parameters())
        runtime_info = dict(pid=os.getpid(), model_instance_id=id(runtime.model), model_load_count=1,
                            parameter_count=parameter_count, parameter_count_b=parameter_count / 1e9,
                            parameter_scope='NExT-Chat model parameters including segmentation modules required at init',
                            model_class=type(runtime.model).__name__, model_dtype=str(next(runtime.model.parameters()).dtype),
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
        profile = request(runtime, record, index, device, profile=True)
        profile.update(**runtime_info, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('raw_normalized_xyxy', 'pred_xyxy')})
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
