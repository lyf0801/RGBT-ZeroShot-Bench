#!/usr/bin/env python3
"""One-process LLaVA-Grounding RGB efficiency measurement on FLIR/test."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'),
                str(ROOT / '.venvs/llava_grounding_t_zenith/lib/python3.10/site-packages'),
                str(ROOT / 'vendor/LLaVA-Grounding'),
                str(ROOT / 'vendor/LLaVA-Grounding/llava/model/openseed/body/encoder/ops')]

import torch
from PIL import Image

from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE, single_sample_summary, validate_profile_sample
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
ANNOTATIONS = DATA / 'ref_data_shuffled'
IMAGE_ROOT = DATA / 'image_data/rgbtvg/rgbtvg-images/all/rgb'
MODEL = ROOT / 'checkpoints/llava-grounding-v0-7b'
CLIP = ROOT / 'checkpoints/clip-vit-large-patch14'
ACCEPTED = ROOT / 'configs/efficiency/llava_grounding.json'
HISTORY = ROOT / 'runs/custom_official_rgb/llava_grounding/full'
SOURCE = ROOT / 'vendor/LLaVA-Grounding'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
SOURCE_COMMIT = '668b7cc3d536ee721d09d04eeff56f8221d72e62'
WEIGHT_REVISION = '46a8a3859b436b98a0d39330b083fcfa36de279a'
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


def ground_truth(record):
    x, y, width, height = map(int, record[2])
    return [x, y, x + width, y + height]


def resolve_rgb(filename):
    path = IMAGE_ROOT / str(filename)
    if path.is_file():
        return path
    if path.is_symlink():
        target = os.readlink(path)
        old_prefix = '../../'
        if target.startswith(old_prefix):
            relocated = ROOT.parents[1] / target[len(old_prefix):]
            if relocated.is_file():
                return relocated
    raise FileNotFoundError(path)


def environment():
    expected_python = ROOT.parents[1] / 'miniconda3/envs/pytorch2.3.1/bin/python3.10'
    if Path(sys.executable).resolve() != expected_python.resolve():
        raise ValueError(f'Use the configured LLaVA interpreter: {expected_python}')
    packages = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'accelerate', 'timm', 'detectron2', 'mmdet', 'fvcore')}
    if packages['transformers'] != '4.34.0' or packages['mmdet'] != '2.28.2':
        raise ValueError(f'Unexpected LLaVA-Grounding environment: {packages}')
    return dict(packages=packages, executable=sys.executable, python=sys.version,
                torch=torch.__version__, cuda=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))


def verify_assets(accepted):
    actual_commit = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != SOURCE_COMMIT or accepted.get('source_commit') != SOURCE_COMMIT:
        raise ValueError(f'Unexpected LLaVA-Grounding source revision: {actual_commit}')
    if accepted.get('weight_revision') != WEIGHT_REVISION:
        raise ValueError('LLaVA-Grounding checkpoint revision differs from accepted RGB protocol')
    for name, digest in accepted['model_shards'].items():
        path = MODEL / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'LLaVA-Grounding checkpoint hash mismatch: {path}')
    if sha256(CLIP / 'pytorch_model.bin') != accepted['clip_checkpoint_sha256']:
        raise ValueError('LLaVA CLIP checkpoint hash differs from accepted RGB protocol')
    return actual_commit


def load_plan():
    from rgb_efficiency_compat import load_rgb_protocol
    accepted = load_rgb_protocol(HISTORY, ACCEPTED, exact=True)
    if accepted.get('input_modality') != 'RGB' or accepted.get('precision') != 'FP16 (official loader)':
        raise ValueError('Accepted LLaVA-Grounding protocol is not the official RGB FP16 path')
    if accepted.get('preprocessing') != 'official Flickr mapper: CLIP-L/14 processor and 1024-square ResizeScale+FixedSizeCrop':
        raise ValueError('LLaVA-Grounding preprocessing protocol differs')
    commit = verify_assets(accepted)
    train_path = split_path(ANNOTATIONS, DATASET, 'train')
    test_path = split_path(ANNOTATIONS, DATASET, 'test')
    hashes = {'train': sha256(train_path), 'test': sha256(test_path)}
    for split, digest in hashes.items():
        if accepted['annotations'][f'{DATASET}/{split}'] != digest:
            raise ValueError(f'Accepted LLaVA FLIR/{split} annotation hash differs')
    train = torch.load(train_path, map_location='cpu', weights_only=False)
    test = torch.load(test_path, map_location='cpu', weights_only=False)
    if len(test) != REQUESTS:
        raise ValueError(f'Expected {REQUESTS} FLIR/test records, got {len(test)}')
    test_images = {str(row[0]) for row in test}
    warmup = [(index, row) for index, row in enumerate(train)
              if str(row[0]) not in test_images][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError('Could not select 20 image-disjoint FLIR/train warmups')
    for index, record in warmup + list(enumerate(test)):
        if not str(record[3]).strip():
            raise ValueError(f'Empty LLaVA expression at FLIR record {index}')
        resolve_rgb(record[0])
    history = read_jsonl(HISTORY / DATASET / 'test_predictions.jsonl')
    if len(history) != REQUESTS:
        raise ValueError(f'Accepted LLaVA FLIR/test RGB history incomplete: {len(history)}')
    for index, (record, row) in enumerate(zip(test, history)):
        if (row.get('index') != index or row.get('filename') != record[0]
                or row.get('caption') != str(record[3])
                or row.get('gt_xyxy') != ground_truth(record)):
            raise ValueError(f'Accepted LLaVA RGB history identity mismatch at FLIR/test/{index}')
    validate_profile_sample(dict(index=0, split='test', filename=str(test[0][0]),
                                 caption=str(test[0][3])))
    return accepted, train_path, test_path, warmup, list(enumerate(test)), hashes, commit


def initialize_backend():
    source = SOURCE
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(source / 'llava/model/openseed/body/encoder/ops'))
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower

    original_clip_config_descriptor = CLIPVisionConfig.__dict__['from_pretrained']
    original_clip_config_from_pretrained = CLIPVisionConfig.from_pretrained
    def load_local_clip_config(cls, pretrained_model_name_or_path, *args, **kwargs):
        if pretrained_model_name_or_path == 'openai/clip-vit-large-patch14':
            pretrained_model_name_or_path = str(CLIP)
        return original_clip_config_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
    CLIPVisionConfig.from_pretrained = classmethod(load_local_clip_config)

    def load_local_clip(self):
        self.image_processor = CLIPImageProcessor.from_pretrained(str(CLIP))
        self.vision_tower = CLIPVisionModel.from_pretrained(str(CLIP))
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True
    CLIPVisionTower.load_model = load_local_clip

    from llava.eval.LLaVA_G_Eval import Evaluator_MM, Evaluator_MM_Inter
    from llava import conversation as conversation_lib
    from llava.mm_utils import tokenizer_image_token

    def load_parameters_compat(self, model_path):
        loaded = {}
        for filename in os.listdir(model_path):
            if filename.endswith('.bin') and filename.startswith('pytorch_model'):
                loaded.update(torch.load(os.path.join(model_path, filename), map_location='cpu'))
        rotary = [key for key in loaded if key.endswith('.rotary_emb.inv_freq')]
        if rotary and len(rotary) != 32:
            raise ValueError(f'Unexpected rotary buffer count: {len(rotary)}')
        for key in rotary:
            del loaded[key]
        print(f'Loading checkpoint strictly; omitted {len(rotary)} deterministic rotary buffers', flush=True)
        self.model.load_state_dict(loaded, strict=True)
    original_load_parameters = Evaluator_MM.load_parameters
    Evaluator_MM.load_parameters = load_parameters_compat

    def preprocess_official_demo(sources, tokenizer, has_image=False):
        conv = conversation_lib.default_conversation.copy()
        roles = {'human': conv.roles[0], 'gpt': conv.roles[1]}
        conv.messages = []
        for source in sources:
            for sentence in source:
                conv.append_message(roles[sentence['from']], sentence['value'])
        prompt = conv.get_prompt()
        prompt = 'ASSISTANT: '.join(prompt.split('ASSISTANT: ')[:-1]) + 'ASSISTANT:'
        prompt = prompt.replace('</s>', '')
        if has_image:
            input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors='pt').unsqueeze(0)
        else:
            input_ids = tokenizer(prompt, return_tensors='pt').input_ids
        return {'input_ids': input_ids, 'labels': input_ids.clone()}

    vision_cfg = SOURCE / 'configs/openseed/openseed_swint_lang_joint_2st_visual_prompt.yaml'
    inter_cfg = SOURCE / 'configs/semsam/visual_prompt_encoder.yaml'
    from detectron2.config import LazyConfig
    original_config_load = LazyConfig.load
    original_connect = socket.socket.connect
    initialization_configs = {vision_cfg.resolve(), inter_cfg.resolve()}

    def load_offline_config(filename, *args, **kwargs):
        cfg = original_config_load(filename, *args, **kwargs)
        if Path(filename).resolve() in initialization_configs:
            cfg.MODEL.BACKBONE.LOAD_PRETRAINED = False
            print(f'Offline initialization: skip redundant Swin pretraining for {Path(filename).name}', flush=True)
        return cfg

    def refuse_network(sock, address):
        raise RuntimeError(f'Unexpected network access during offline initialization: {address}')

    LazyConfig.load = staticmethod(load_offline_config)
    socket.socket.connect = refuse_network
    try:
        backend = Evaluator_MM_Inter(str(MODEL.resolve()), str(vision_cfg), str(inter_cfg))
    finally:
        Evaluator_MM.load_parameters = original_load_parameters
        LazyConfig.load = staticmethod(original_config_load)
        socket.socket.connect = original_connect
        CLIPVisionConfig.from_pretrained = original_clip_config_descriptor
    backend.data_mapper.preprocess = preprocess_official_demo
    return backend


def request(backend, record, index, timed=False, profile=False):
    image_path = resolve_rgb(record[0])
    with Image.open(image_path) as image:
        width, height = image.size
    prompt = f'{str(record[3]).strip()} (with grounding)'
    conversation = [{'from': 'human', 'value': '<image> ' + prompt},
                    {'from': 'gpt', 'value': 'Placeholder.'}]
    item = dict(file_name=str(image_path), image_id=index, question_id=index,
                width=width, height=height, conversations=[[conversation, None]], points=None)
    started = time.perf_counter_ns() if timed else None
    if profile:
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA],
                with_flops=True, record_shapes=False, profile_memory=False) as trace:
            mapped = backend.data_mapper(item)[0]
            model_device = next(backend.model.parameters()).device
            for key, value in mapped.items():
                if isinstance(value, torch.Tensor):
                    mapped[key] = value.to(model_device)
            with torch.inference_mode():
                response, boxes, _, _ = backend.evaluate_sample([mapped])
            torch.cuda.synchronize()
        ops = Counter()
        other = Counter()
        omitted = Counter()
        for event in trace.key_averages():
            flops = int(getattr(event, 'flops', 0) or 0)
            if flops and event.key in MAC_OPERATORS:
                ops[event.key] += flops
            elif flops:
                other[event.key] += flops
            else:
                omitted[event.key] += int(event.count)
        macs = sum(ops.values()) / 2
        gmac = macs / 1e9 if macs else None
        profile_ops = dict(status='partial' if gmac else 'no_supported_mac_estimate',
                           gmacs=gmac, gflops=2*gmac if gmac is not None else None,
                           counted_mac_operators=sorted(MAC_OPERATORS),
                           profiler_flops_by_operator=dict(ops),
                           profiler_non_mac_flops_by_operator=dict(other),
                           profiler_ops_without_flop_estimate=dict(omitted))
    else:
        mapped = backend.data_mapper(item)[0]
        model_device = next(backend.model.parameters()).device
        for key, value in mapped.items():
            if isinstance(value, torch.Tensor):
                mapped[key] = value.to(model_device)
        with torch.inference_mode():
            response, boxes, _, _ = backend.evaluate_sample([mapped])
        torch.cuda.synchronize()
        profile_ops = {}
    pred = None
    if boxes and boxes[0] is not None and len(boxes[0]):
        box = boxes[0][0].detach().float().cpu().reshape(-1).tolist()
        ratio = min(width, height) / max(width, height)
        if width > height:
            box[1] /= ratio
            box[3] /= ratio
        elif height > width:
            box[0] /= ratio
            box[2] /= ratio
        box = [box[0]*width, box[1]*height, box[2]*width, box[3]*height]
        if all(torch.isfinite(torch.tensor(box)).tolist()) and box[2] > box[0] and box[3] > box[1]:
            pred = box
    gt = ground_truth(record)
    result = dict(index=index, split='test', filename=str(record[0]), caption=str(record[3]),
                  width=width, height=height, prompt=prompt, response=response,
                  pred_xyxy=pred, gt_xyxy=gt,
                  iou=float(box_iou_float32(pred, gt)) if pred is not None else 0.0,
                  invalid=pred is None, **profile_ops)
    if timed:
        result['request_seconds'] = (time.perf_counter_ns() - started) / 1e9
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    packages = environment()
    accepted, train_path, test_path, warmup, test, hashes, commit = load_plan()
    print(f'Preflight: LLaVA-Grounding RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUP}; '
          'batch=1; FP16/official Flickr mapper/greedy native path; fixed GMAC sample=test index0', flush=True)
    if args.check_only:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if args.smoke_only:
        backend = initialize_backend()
        result = request(backend, test[0][1], 0)
        print(f"GPU smoke passed: {torch.cuda.get_device_name(0)}; "
              f"model={type(backend.model).__name__}; pred_valid={not result['invalid']}; "
              f"mapped_box={result['pred_xyxy']}", flush=True)
        return
    output = args.output.resolve()
    allowed = (ROOT / 'runs/efficiency_rgb/llava_grounding').resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Output must be a fresh directory under {allowed}')
    output.mkdir(parents=True, exist_ok=False)
    source_files = [Path(__file__), ROOT / 'scripts/custom_tasks/llava_grounding_rgb_efficiency_zenith.sh',
                    ROOT / 'scripts/evaluate_llava_grounding.py', ROOT / 'scripts/rexseek_resume.py',
                    ROOT / 'scripts/rgb_efficiency_compat.py', ROOT / 'configs/verification_files.json',
                    ROOT / 'scripts/rgb_efficiency_support.py', ROOT / 'scripts/rgb_efficiency_single_sample.py']
    atomic_json(output / 'protocol.json', dict(
        method='LLaVA-Grounding v0 7B + official 0.3B grounding module', modality='RGB',
        accepted_rgb_root=str(HISTORY), accepted_rgb_protocol_sha256=sha256(HISTORY / 'protocol.json'),
        release_rgb_protocol_sha256=sha256(ACCEPTED),
        environment=packages, source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        official_source_commit=commit, model_protocol=accepted,
        execution='one official Evaluator_MM_Inter load; 20 image-disjoint FLIR/train warmups; full FLIR/test timing; reuse same backend for fixed test index0 GMACs; no reload or extra warmup',
        measurement_boundary='full native request: image read, official Flickr data mapper, device transfer, evaluate_sample, first predicted_boxes entry and original-size coordinate restoration; CUDA synchronized; IoU and writes outside',
        warmup_count=WARMUP, test_count=REQUESTS, batch_size=1, concurrency=1,
        warmup_policy='first 20 FLIR/train rows whose image is absent from full FLIR/test',
        gmac_policy='one fixed FLIR/test index0 request; supported matrix/convolution operators only; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',
        nvml_sampling_target_ms=10, nvml_process_enforcement=False,
        annotations={DATASET: hashes}))

    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        load_started = time.perf_counter()
        backend = initialize_backend()
        model_device = next(backend.model.parameters()).device
        torch.cuda.synchronize()
        unique = {id(parameter): parameter for parameter in backend.model.parameters()}
        parameter_count = sum(parameter.numel() for parameter in unique.values())
        runtime = dict(pid=os.getpid(), model_instance_id=id(backend.model), model_load_count=1,
                       parameter_count=parameter_count, parameter_count_b=parameter_count/1e9,
                       parameter_scope='all unique LLaVA-Grounding and OpenSeeD backend parameters',
                       model_class=type(backend.model).__name__, model_device=str(model_device),
                       model_dtype=str(next(backend.model.parameters()).dtype),
                       gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid,
                       load_seconds=time.perf_counter()-load_started)
        atomic_json(output / 'runtime.json', runtime)
        torch.cuda.reset_peak_memory_stats()

        stage = 'warmup'
        sampler.set_phase(stage)
        warm_started = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf-8') as stream:
            for done, (train_index, record) in enumerate(warmup, 1):
                row = request(backend, record, train_index)
                row['split'] = 'train'
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if done % WARMUP == 0:
                    os.fsync(stream.fileno())
                    print(f'rgbtvg_flir/train warmup {done}/{WARMUP} elapsed={time.perf_counter()-warm_started:.1f}s', flush=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stage = 'measure'
        sampler.set_phase(stage)
        measured = []
        measure_started = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf-8') as stream:
            for done, (index, record) in enumerate(test, 1):
                row = request(backend, record, index, timed=True)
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

        wall = time.perf_counter()-measure_started
        sampler.set_phase('measure_finished')
        sampler.stop()
        nvml = sampler.summary()
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf-8') as stream:
            stream.writelines(json.dumps(row, allow_nan=False)+'\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**runtime, wall_seconds=wall,
                       pytorch_peak_memory=dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                                                reserved_bytes=torch.cuda.max_memory_reserved()),
                       nvml=nvml, complete_formal_result=not nvml['sampling_errors'])
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Timing/VRAM saved before fixed-sample GMACs: {output}/measure_summary.json', flush=True)

        stage = 'profile'
        index, record = test[0]
        validate_profile_sample(dict(index=index, split='test', filename=str(record[0]), caption=str(record[3])))
        profile = request(backend, record, index, profile=True)
        profile.update(**runtime, fixed_sample=PROFILE_SAMPLE, model_reused=True,
                       model_reloaded=False, extra_warmup=False,
                       timing_prediction_equal={key: profile.get(key) == measured[0].get(key)
                                                for key in ('pred_xyxy', 'response')})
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
