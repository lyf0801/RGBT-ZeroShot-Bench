#!/usr/bin/env python3
"""One-load efficiency session for the retained native GLIP-L RGB run."""
import argparse
from collections import Counter
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
import hashlib
import numpy as np
import eval_glip_zeroshot as baseline
from glip_l_rgb_efficiency_runtime import Runtime, assert_native_parity, image_tensor_parity, decoded_pair
from rgbt_glip.metric import groundbench_iou
from mmengine.config import Config
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

SAVED_RGB=ROOT/'runs/custom_official_rgb/glip_l/full'
SOURCE=ROOT / 'adapters/glip'
DATA=ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
DATASET='rgbtvg_flir'
REQUESTS=2104
WARMUP=20
PINNED_PACKAGES={'torch':'2.1.2+cu121','torchvision':'0.16.2+cu121','mmcv':'2.1.0',
    'mmengine':'0.10.7','mmdet':'3.3.0','transformers':'4.39.3','numpy':'1.26.4',
    'Pillow':'11.3.0','tokenizers':'0.15.2'}
MODEL=ROOT/'checkpoints/glip_l_mmdet-abfe026b.pth'

MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def environment(diagnostic):
    import transformers,mmcv,mmdet
    versions={name:importlib.metadata.version(name) for name in PINNED_PACKAGES}
    if versions!=PINNED_PACKAGES:raise ValueError(f'Original GLIP package versions differ: {versions}')
    base=ROOT.parents[1]/'miniconda3/envs/GLIP'
    if Path(sys.executable).absolute()!=base/'bin/python' or sys.flags.no_site:
        raise ValueError('Use original GLIP interpreter with normal startup')
    if not Path(torch.__file__).samefile(base/'lib/python3.9/site-packages/torch/__init__.py'):
        raise ValueError('Original dedicated GLIP torch was not imported')
    if mmdet.__version__ != PINNED_PACKAGES['mmdet']:
        raise ValueError('Unexpected MMDetection import')
    return dict(packages=versions,python=sys.version,executable=sys.executable,
        torch_file=torch.__file__,transformers_file=transformers.__file__,mmdet_file=mmdet.__file__,
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),torch_threads=torch.get_num_threads(),
        sys_path=sys.path,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark)


def image_path(filename,modality):
    path=DATA/f'image_data/flir/{modality}'/filename
    if path.is_file():return path
    # Resolve relocated image links without rewriting them.
    resolved=Path(os.path.realpath(path))
    old=Path('../..')
    if resolved.is_relative_to(old):
        mapped=ROOT.parents[1]/resolved.relative_to(old)
        if mapped.is_file():return mapped
    raise FileNotFoundError(path)


def plan():
    accepted=json.loads((SAVED_RGB/'run.json').read_text())
    assert accepted['status']=='completed' and accepted['precision']=='FP32'
    args=accepted['arguments']
    assert args['batch_size']==1 and args['seed']==42 and args['workers']==2
    assert (args['short_edge'],args['max_edge'])==(800,1333) and args['input_modes']==['rgb']
    assert baseline.checked_checkpoint(MODEL,'l')==accepted['checkpoint_sha256']
    old_audit=json.loads((SAVED_RGB/'checkpoint_audit.json').read_text())
    assert old_audit['source_kind']=='single_rgb_glip'
    assert not any(old_audit[k] for k in ('missing','unexpected','shape_mismatch'))
    metrics=json.loads((SAVED_RGB/'metrics.json').read_text())
    assert len(metrics)==18 and sum(v['num_samples'] for v in metrics)==51164
    assert all(v['status']=='ok' and v['input_mode']=='rgb' for v in metrics)
    recs={}
    for split in ('train','test'):
        recs[split]=torch.load(DATA/'ref_data_shuffled'/DATASET/f'{DATASET}_{split}.pth',map_location='cpu')
    assert len(recs['test'])==REQUESTS
    names={r[0] for r in recs['test']}
    warm=[(i,r) for i,r in enumerate(recs['train']) if r[0] not in names][:WARMUP]
    assert len(warm)==WARMUP
    def prepare(split,items):
        result=[]
        for i,r in items:
            x,y,w,h=map(int,r[2])
            identity=dict(dataset=DATASET,split=split,index=i,filename=r[0],caption=str(r[3]),
                width=int(r[1]['width']),height=int(r[1]['height']),gt_xyxy=[float(x),float(y),float(x+w),float(y+h)])
            result.append((identity,(image_path(r[0],'rgb'),image_path(r[0],'ir'))))
        return result
    warmup,test=prepare('train',warm),prepare('test',enumerate(recs['test']))
    history=[json.loads(l) for l in (SAVED_RGB/'flir/rgb/test.jsonl').read_text().splitlines()]
    assert len(history)==REQUESTS
    for (identity,_),row in zip(test,history):
        assert (identity['index'],identity['filename'],identity['caption'],identity['gt_xyxy'])==(row['img_id'],row['filename'],row['expression'],row['bbox_gt'])
        assert abs(iou(row['bbox_pred'],row['bbox_gt'])-row['iou'])<1e-10
    history=[dict(row,pred_xyxy=row['bbox_pred']) for row in history]
    validate_profile_sample(test[0][0])
    return accepted,warmup,test,history


def read_image(path):return decoded_pair(path)


def infer(runtime,image,path,identity):return runtime(image,path,identity)


def iou(pred,gt):return groundbench_iou(pred,gt) if pred is not None else 0.


def parameters(model):
    unique = {id(value): value for value in model.parameters()}
    dtypes = Counter()
    for value in unique.values():
        dtypes[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtypes), scope='whole retained original GLIP wrapper including unused copied IR tower; active RGB-only count reported separately; unique stored parameters', **baseline.parameter_counts(model))


def progress(stage, done, count, started):
    if done % 20 == 0 or done == count:
        print(f'{stage}: {done}/{count} elapsed={time.perf_counter()-started:.1f}s', flush=True)


def profile_request(runtime, image, path, identity):
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            with_flops=True, record_shapes=False, profile_memory=False) as profiler:
        result = infer(runtime, image, path, identity)
        torch.cuda.synchronize()
    counted, omitted = Counter(), Counter()
    for event in profiler.key_averages():
        if event.flops and event.key in MAC_OPERATORS:
            counted[event.key] += int(event.flops)
        elif not event.flops:
            omitted[event.key] += int(event.count)
    flops = sum(counted.values())
    return dict(result, status='partial' if flops else 'no_supported_mac_estimate',
                gmacs=flops / 2e9 if flops else None, gflops=flops / 1e9 if flops else None,
                generated_tokens=None, generated_tokens_note='N/A: GLIP is a native text-conditioned detector, not autoregressive text generation',
                profiler_flops_by_operator=dict(counted), profiler_ops_without_flop_estimate=dict(omitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    # Original native main sets four threads and seed42, preserved by Runtime.
    torch.set_num_threads(4)
    packages = environment(diagnostic)
    accepted, warmup, test, history = plan()
    print(f'Preflight: GLIP-L RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'native GLIP FP32 whole expression/top-score single box short800/max1333; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for formal efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'glip_l').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh output directory under {allowed}')
    parity = assert_native_parity()
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources=[Path(__file__),ROOT/'scripts/custom_tasks/glip_l_rgb_efficiency.sh',
        ROOT/'scripts/glip_l_rgb_efficiency_runtime.py',ROOT/'scripts/evaluate_glip_official_all.py',
        ROOT/'scripts/custom_tasks/glip_l.sh',ROOT/'scripts/rgb_efficiency_support.py',
        ROOT/'scripts/rgb_efficiency_single_sample.py']
    native_sources=[SOURCE/n for n in ['eval_glip_zeroshot.py','glip_pipeline.py','rgbt_glip/data.py',
        'rgbt_glip/model.py','rgbt_glip/zeroshot.py','rgbt_glip/metric.py','configs/rgbt_glip_l.py']]
    atomic_json(output/'protocol.json',dict(
        method='GLIP-L',modality='RGB',accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB/'run.json'),accepted_inference_protocol=accepted,
        environment=packages,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        native_source_sha256={str(p.relative_to(SOURCE)):sha256(p) for p in native_sources},
        native_ast_parity=parity,native_runtime='same dedicated GLIP env; native make_config, strict loader, ZeroShotGLIP RGB branch, unchanged transform tail/test_step/topscore clipping; IoU excluded from timer',
        diagnostic_only=diagnostic,requested_test_size=count,formal_test_size=REQUESTS,
        warmup_requests=WARMUP,batch_size=1,concurrency=1,repetitions=1,
        warmup_policy='first20 train requests with image filenames absent from full FLIR/test',
        execution='load once; warm up once; save all timing/VRAM; same model profiles fixed index0; no reload or extra warmup',
        timing='native six-channel container preparation/resize/pack/H2D/normalization/RGB-only Swin+FPN/BERT/dyhead/NMS/topscore+clip; CUDA sync; disk/IoU/serialization excluded',
        input_note='paired loader retained for identical wrapper; input_mode=rgb bypasses copied IR backbone/neck, no thermal visual feature used',
        nvml_target_interval_ms=10,nvml_process_enforcement=False,gmac_workload=PROFILE_POLICY,
        gmac_policy='single-sample PARTIAL supported matrix/conv ops; 1GMAC=1e9MAC; 1MAC=2FLOPs; not test-set mean'))
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        torch.cuda.set_device('cuda:0')
        start = time.perf_counter()
        runtime = Runtime(MODEL,'cuda:0')
        def remap(value):
            if isinstance(value,dict):return {k:remap(v) for k,v in value.items()}
            if isinstance(value,(tuple,list)):return [remap(v) for v in value]
            if isinstance(value,str):return value.replace('../',str(ROOT.parent)+'/')
            return value
        saved_config=Config.fromfile(str(SAVED_RGB/'resolved_config.py')).to_dict()
        if remap(saved_config)!=remap(runtime.initial_config):raise ValueError('Native GLIP config differs from retained RGB (beyond mount prefix)')
        loading=dict(model_class=type(runtime.model).__name__,model_dtype=str(next(runtime.model.parameters()).dtype),
            checkpoint=str(MODEL),native_loader='unchanged make_config/MODELS.build/load_rgbt_checkpoint',
            checkpoint_audit=runtime.audit,input_mode=runtime.model.input_mode,seed=42,
            native_parameter_counts=baseline.parameter_counts(runtime.model),native_config_equal_after_path_mapping=True)
        if loading['native_parameter_counts']!=accepted['parameter_counts']:raise ValueError('Original GLIP parameter counts changed')
        atomic_json(output/'resolved_config.json',runtime.initial_config)
        torch.cuda.synchronize()
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=time.perf_counter()-start, loading=loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        comparisons = []
        for identity, path in (warmup[0], test[0]):
            shapes = image_tensor_parity(runtime, path, read_image(path), identity)
            comparisons.append(dict(identity, tensor_shapes=shapes))
        atomic_json(output / 'input_parity.json', dict(
            **parity, native_processor_tensors_equal=True,
            tensor_comparisons=comparisons))

        stage = 'warmup'
        sampler.set_phase(stage)
        start = time.perf_counter()
        with (output / 'warmup.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(warmup, 1):
                result = infer(runtime, read_image(path), path, identity)
                torch.cuda.synchronize()
                append_row(stream, dict(identity, **result))
                progress(stage, done, WARMUP, start)

        stage = 'measured'
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler.set_phase(stage)
        measured = []
        start = time.perf_counter()
        with (output / 'measure_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:count], 1):
                image = read_image(path)
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                result = infer(runtime, image, path, identity)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-begin) / 1e9
                row = dict(identity, **result, width=identity['width'], height=identity['height'],
                           request_seconds=elapsed, iou=iou(result['pred_xyxy'], identity['gt_xyxy']))
                append_row(stream, row)
                measured.append(row)
                progress(stage, done, count, start)
        measured_wall = time.perf_counter()-start
        sampler.set_phase('measure_finished')
        sampler.stop()
        memory = sampler.summary()
        peaks = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
        with (output / 'measure_nvml_samples.jsonl').open('x', encoding='utf8') as stream:
            stream.writelines(json.dumps(row)+'\n' for row in sampler.samples)
            stream.flush()
            os.fsync(stream.fileno())
        sampler.close()
        sampler_closed = True
        summary = timing_summary(measured)
        summary.update(**execution, complete_formal_result=not diagnostic and not memory['sampling_errors'],
                       stage_wall_seconds=measured_wall, pytorch_peak_memory=peaks, nvml=memory,
                       historical_rgb_differences={key: [i for i, (row, old) in enumerate(zip(measured, history))
                                                   if key in old and row.get(key) != old[key]]
                                                   for key in ('expression','pred_xyxy','score')},
                       historical_fields_not_saved={key: [i for i,old in enumerate(history[:count]) if key not in old]
                                                   for key in ()})
        atomic_json(output / 'measure_summary.json', summary)
        print(f'Saved timing/VRAM before GMACs: {output / "measure_summary.json"}', flush=True)

        stage = 'profile'
        profiled = []
        start = time.perf_counter()
        with (output / 'profile_requests.jsonl').open('x', encoding='utf8') as stream:
            for done, (identity, path) in enumerate(test[:PROFILE_REQUESTS], 1):
                validate_profile_sample(identity)
                image = read_image(path)
                result = profile_request(runtime, image, path, identity)
                row = dict(identity, **result, width=identity['width'], height=identity['height'])
                append_row(stream, row)
                profiled.append(row)
                progress(stage, done, PROFILE_REQUESTS, start)
        compute = single_sample_summary(profiled)
        compute.update(**execution, complete_formal_result=not diagnostic and compute['complete_workload'],
                       stage_wall_seconds=time.perf_counter()-start,
                       prediction_differences_from_measure=[i for i, (row, old) in enumerate(zip(profiled, measured))
                           if any(row.get(key) != old.get(key) for key in ('expression','pred_xyxy','score'))])
        atomic_json(output / 'profile_summary.json', compute)
        print(f'Saved single-sample partial-coverage GMACs: {output / "profile_summary.json"}', flush=True)
    except BaseException as error:
        atomic_json(output / f'{stage}_failure.json', dict(
            error=repr(error), traceback=traceback.format_exc(), complete_formal_result=False))
        raise
    finally:
        if not sampler_closed:
            try:
                sampler.stop()
            finally:
                sampler.close()
        lock.close()


if __name__ == '__main__':
    main()
