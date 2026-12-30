#!/usr/bin/env python3
"""One-load efficiency session for the retained native Florence-2-large-ft RGB run."""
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
import evaluate_florence2 as baseline
from florence2_rgb_efficiency_runtime import Runtime, assert_native_parity, image_tensor_parity
from florence2_protocol import parse_postprocessed,build_prompt
from verify_mllm_zero_shot import box_iou_float32
sha256 = baseline.sha256
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

SAVED_RGB = ROOT / 'runs/custom_official_rgb/florence2/full'
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
PINNED_PACKAGES = {'torch':'2.8.0','torchvision':'0.23.0','transformers':'4.45.2',
    'tokenizers':'0.20.3','accelerate':'1.10.1','numpy':'2.2.6','Pillow':'12.3.0',
    'safetensors':'0.8.0','einops':'0.6.1'}
MODEL = ROOT / 'checkpoints/florence2-large-ft'

MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def environment(diagnostic):
    import transformers
    import timm.layers
    versions={name:importlib.metadata.version(name) for name in PINNED_PACKAGES}
    if versions!=PINNED_PACKAGES or torch.__version__!='2.8.0+cu128' or transformers.__version__!='4.45.2':
        raise ValueError(f'Original Florence package versions changed: {versions}')
    local=diagnostic and os.environ.get('FLORENCE_LOCAL_RELOCATION')=='1'
    expected=ROOT/('.venvs/florence2_t_zenith/bin/python' if local else '.venvs/florence2/bin/python')
    if Path(sys.executable).absolute()!=expected or sys.flags.no_site:
        raise ValueError('Use the original Florence interpreter with normal startup')
    origins=dict(torch=Path(torch.__file__).resolve(),transformers=Path(transformers.__file__).resolve(),
                 timm=Path(timm.layers.__file__).resolve())
    expected_origins=dict(torch=ROOT/'.venvs/egm/lib/python3.12/site-packages/torch/__init__.py',
        transformers=ROOT/'.venvs/griffong/lib/python3.12/site-packages/transformers/__init__.py',
        timm=ROOT/'scripts/florence2_runtime_shims/timm/layers.py')
    if origins!=expected_origins:raise ValueError(f'Original Florence import origins differ: {origins}')
    return dict(packages=versions,python=sys.version,executable=sys.executable,
        torch_file=torch.__file__,transformers_file=transformers.__file__,
        import_realpaths={k:str(v) for k,v in origins.items()},
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),torch_threads=torch.get_num_threads(),
        sys_path=sys.path,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,diagnostic_mount_relocation=local)


def image_path(filename):
    path=DATA/'image_data/rgbtvg/rgbtvg-images/all/rgb'/filename
    if path.is_file():return path
    # Resolve relocated image links without rewriting them.
    resolved=Path(os.path.realpath(path))
    old=Path('../..')
    if resolved.is_relative_to(old):
        mapped=ROOT.parents[1]/resolved.relative_to(old)
        if mapped.is_file():return mapped
    raise FileNotFoundError(path)


def plan():
    import subprocess
    accepted=json.loads((SAVED_RGB/'protocol.json').read_text())
    expected=dict(model=baseline.MODEL,model_revision=baseline.REVISION,rgb_only=True,
        prompt=build_prompt('{expression}'),generation=dict(max_new_tokens=1024,do_sample=False,num_beams=3),
        evaluator_sha256=sha256(ROOT/'scripts/evaluate_florence2.py'),
        parser_sha256=sha256(ROOT/'scripts/florence2_protocol.py'),
        input_helper_sha256=sha256(ROOT/'scripts/florence2_inputs.py'))
    if any(accepted.get(k)!=v for k,v in expected.items()):
        raise ValueError('Retained Florence RGB protocol differs')
    integrity=json.loads((MODEL/'integrity_verified.json').read_text())
    if integrity!=accepted['checkpoint_integrity'] or integrity['repo']!=baseline.MODEL or integrity['revision']!=baseline.REVISION:
        raise ValueError('Original Florence checkpoint provenance changed')
    for name,digest in integrity['sha256'].items():
        if sha256(MODEL/name)!=digest:raise ValueError('Original model weight checksum changed: '+name)
    metrics=json.loads((SAVED_RGB/'metrics.json').read_text())
    full=[v for ds in metrics.values() for v in ds.values()]
    if len(full)!=18 or sum(v['n'] for v in full)!=51164 or any(v['n']!=v['full_split_n'] for v in full):
        raise ValueError('Retained full RGB accuracy results incomplete')
    original_runtime=json.loads((SAVED_RGB/'model_runtime.json').read_text())
    if original_runtime['transformers']!='4.45.2' or original_runtime['torch_dtype']!='float16':
        raise ValueError('Original RGB runtime differs')
    records={}
    for split in ('train','test'):
        path=DATA/'ref_data_shuffled'/DATASET/f'{DATASET}_{split}.pth'
        if sha256(path)!=metrics[DATASET][split]['annotation_sha256']:
            raise ValueError('Annotation checksum changed')
        records[split]=torch.load(path,map_location='cpu',weights_only=False)
    if len(records['test'])!=REQUESTS:raise ValueError('Expected 2104 test requests')
    names={str(row[0]) for row in records['test']}
    warm=[(i,row) for i,row in enumerate(records['train']) if str(row[0]) not in names][:WARMUP]
    if len(warm)!=WARMUP:raise ValueError('20 independent train warmups unavailable')
    def prepare(split,items):
        return [(dict(dataset=DATASET,split=split,index=i,filename=str(row[0]),caption=str(row[3]),
                      gt_xyxy=baseline.gt_box(row)), image_path(str(row[0]))) for i,row in items]
    warmup,test=prepare('train',warm),prepare('test',enumerate(records['test']))
    history=[json.loads(line) for line in (SAVED_RGB/DATASET/'test_predictions.jsonl').read_text().splitlines()]
    if len(history)!=REQUESTS:raise ValueError('Historical test predictions incomplete')
    for (identity,_),row in zip(test,history):
        if any(row[k]!=v for k,v in identity.items() if k not in ('dataset','split')):
            raise ValueError('Historical test identity mismatch')
        selection=parse_postprocessed(row['postprocessed'],row['width'],row['height'],row['caption'])
        decoded=selection['pred_xyxy']
        if any(selection[k]!=row[k] for k in selection):raise ValueError('Historical Florence selection differs')
        if decoded!=row['pred_xyxy'] or abs(iou(decoded,row['gt_xyxy'])-row['iou'])>1e-6:
            raise ValueError('Historical native parser/score mismatch')
    validate_profile_sample(test[0][0])
    return accepted,warmup,test,history


def read_image(path):
    with Image.open(path) as source:return source.convert('RGB')


def infer(runtime,image,path,identity):
    return runtime(image,identity['caption'],identity['index'])


def iou(pred,gt):return float(box_iou_float32(pred,gt)) if pred is not None else 0.


def parameters(model):
    unique = {id(value): value for value in model.parameters()}
    dtypes = Counter()
    for value in unique.values():
        dtypes[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtypes), scope='whole native Florence: DaViT vision encoder, projection/positions, joint encoder and autoregressive decoder; unique stored parameters')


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
                generated_tokens=None, generated_tokens_note='original runtime returns decoded text; generation is not patched to count tokens',
                profiler_flops_by_operator=dict(counted), profiler_ops_without_flop_estimate=dict(omitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--diagnostic-limit', type=int, choices=range(1, 21), metavar='1..20')
    args = parser.parse_args()
    diagnostic = args.plan_only or args.diagnostic_limit is not None
    # Original launcher sets OMP_NUM_THREADS=4; no inference flag is changed here.
    packages = environment(diagnostic)
    accepted, warmup, test, history = plan()
    print(f'Preflight: Florence-2-large-ft RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'native768 FP16 caption-to-phrase greedy3beam1024; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for formal efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'florence2').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh output directory under {allowed}')
    parity = assert_native_parity()
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources=[Path(__file__),ROOT/'scripts/custom_tasks/florence2_rgb_efficiency.sh',
        ROOT/'scripts/florence2_rgb_efficiency_runtime.py',ROOT/'scripts/florence2_protocol.py',ROOT/'scripts/florence2_inputs.py',
        ROOT/'scripts/evaluate_florence2.py',ROOT/'scripts/rgb_efficiency_support.py',
        ROOT/'scripts/rgb_efficiency_single_sample.py',ROOT/'scripts/custom_tasks/florence2.sh']
    atomic_json(output/'protocol.json',dict(
        method='Florence-2-large-ft',modality='RGB',accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB/'protocol.json'),accepted_inference_protocol=accepted,
        environment=packages,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        native_ast_parity=parity,native_runtime='original evaluate_florence2 loader/inference AST compiled directly; no generation, prompt, budget, parser or selection rewrite',
        diagnostic_only=diagnostic,requested_test_size=count,formal_test_size=REQUESTS,
        warmup_requests=WARMUP,batch_size=1,concurrency=1,repetitions=1,
        warmup_policy='first20 train requests with image filenames absent from full FLIR/test',
        execution='load once; warm up once; save all timing/VRAM; same model profiles fixed index0; no reload or extra warmup',
        timing='original decoded RGB and verbatim expression through native processor/budget/H2D/Florence beam generation/postprocess/label selection; CUDA sync; disk/IoU/serialization excluded',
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
        loading=dict(model_class=type(runtime.model).__name__,model_dtype=str(runtime.model.dtype),
            checkpoint=str(MODEL),native_loader='original RGB AutoProcessor and AutoModel AST',
            generation=accepted['generation'],seed_policy='original RGB has no explicit request seeding',
            image_processor=runtime.processor.image_processor.to_dict())
        if loading['image_processor']!=json.loads((SAVED_RGB/'model_runtime.json').read_text())['processor']:
            raise ValueError('Original Florence image processor settings differ')
        torch.cuda.synchronize()
        execution = dict(pid=os.getpid(), runtime_instance_id=id(runtime), model_instance_id=id(runtime.model),
                         model_load_count=1, warmup_requests=WARMUP, diagnostic_only=diagnostic)
        atomic_json(output / 'runtime.json', dict(
            **execution, startup_seconds=time.perf_counter()-start, loading=loading,
            parameters=parameters(runtime.model), environment=packages,
            gpu=torch.cuda.get_device_name(0), gpu_uuid=sampler.uuid))
        comparisons = []
        for identity, path in (warmup[0], test[0]):
            shapes = image_tensor_parity(runtime, path, read_image(path), identity['caption'])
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
                row = dict(identity, **result, width=image.width, height=image.height,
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
                                                   for key in ('response','pred_xyxy','selected_index','selected_label','input_context','postprocessed')},
                       historical_fields_not_saved={key: [i for i,old in enumerate(history[:count]) if key not in old]
                                                   for key in ('input_context',)})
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
                row = dict(identity, **result, width=image.width, height=image.height,
                           input_shapes=comparisons[1]['tensor_shapes']['tensor_shapes'])
                append_row(stream, row)
                profiled.append(row)
                progress(stage, done, PROFILE_REQUESTS, start)
        compute = single_sample_summary(profiled)
        compute.update(**execution, complete_formal_result=not diagnostic and compute['complete_workload'],
                       stage_wall_seconds=time.perf_counter()-start,
                       prediction_differences_from_measure=[i for i, (row, old) in enumerate(zip(profiled, measured))
                           if any(row.get(key) != old.get(key) for key in ('response','pred_xyxy','selected_index','selected_label','input_context','postprocessed'))])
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
