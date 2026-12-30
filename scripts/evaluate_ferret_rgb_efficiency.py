#!/usr/bin/env python3
"""One-load efficiency session for the retained native Ferret-13B RGB run."""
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
import evaluate_ferret as baseline
import ferret_runtime as native
Runtime = native.FerretRuntime
from verify_mllm_zero_shot import box_iou_float32
sha256 = baseline.sha256
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_REQUESTS, PROFILE_POLICY, validate_profile_sample, single_sample_summary
from rgb_efficiency_support import NvmlSampler, atomic_json, timing_summary

SAVED_RGB = ROOT / 'runs/custom_official_rgb/ferret/full'
DATA = ROOT.parent / 'dataset_and_pretrain_model/datasets/VG'
DATASET = 'rgbtvg_flir'
REQUESTS = 2104
WARMUP = 20
PINNED_PACKAGES = {'torch':'2.3.1+cu121','torchvision':'0.18.1','transformers':'4.28.0.dev0',
    'tokenizers':'0.13.3','accelerate':'0.21.0','numpy':'1.26.0','Pillow':'12.0.0',
    'sentencepiece':'0.1.99','safetensors':'0.7.0','einops':'0.8.1'}
MODEL = ROOT / 'checkpoints/ferret-13b'
MAC_OPERATORS = {'aten::mm', 'aten::bmm', 'aten::addmm', 'aten::conv2d'}


def environment(diagnostic):
    import transformers
    versions={name:importlib.metadata.version(name) for name in PINNED_PACKAGES}
    if versions!=PINNED_PACKAGES or torch.__version__!='2.3.1+cu121' or transformers.__version__!='4.28.0.dev0':
        raise ValueError(f'Original dedicated Ferret dependencies changed: {versions}')
    expected=ROOT/('.venvs/ferret_t_zenith/bin/python' if diagnostic and os.environ.get('FERRET_LOCAL_RELOCATION')=='1' else '.venvs/ferret/bin/python')
    if Path(sys.executable).absolute()!=expected or sys.flags.no_site:
        raise ValueError('Use the original Ferret interpreter with normal startup')
    if not Path(transformers.__file__).samefile(ROOT/'.venvs/ferret/lib/python3.10/site-packages/transformers/__init__.py'):
        raise ValueError('Must import original Ferret Transformers, never a mixed alternative')
    return dict(packages=versions, python=sys.version, executable=sys.executable,
        torch_file=torch.__file__, transformers_file=transformers.__file__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        torch_threads=torch.get_num_threads(), sys_path=sys.path,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark)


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
    expected=dict(model='Ferret-13B official delta + Vicuna-v1.3',source_commit=native.COMMIT,
        input_modality='RGB',input_size=[336,336],precision='FP16; no quantization',
        preprocessing='official CLIPImageProcessor_GIT resize [336,336]; no center crop',
        prompt='What is the location of {phrase_without_commas} in the image?',conversation='ferret_v1',
        generation=dict(do_sample=True,temperature=.001,top_p=None,num_beams=1,max_new_tokens=1024),
        seed_policy='torch.manual_seed(sample_index) before each generation',limit=None)
    if any(accepted.get(k)!=v for k,v in expected.items()):
        raise ValueError('Original Ferret RGB protocol changed')
    commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/Ferret'),'rev-parse','HEAD'],text=True).strip()
    if commit!=native.COMMIT:raise ValueError('Pinned author source revision changed')
    if json.loads((MODEL/'merge_provenance.json').read_text())!=accepted['merge_provenance']:
        raise ValueError('Original merged-weight provenance changed')
    for name,digest in accepted['merge_provenance']['merged_sha256'].items():
        if sha256(MODEL/name)!=digest:raise ValueError('Original merged-weight checksum changed: '+name)
    vision=ROOT/'checkpoints/clip-vit-large-patch14-336'
    integrity=json.loads((vision/'integrity_verified.json').read_text())
    for name,digest in integrity['sha256'].items():
        if sha256(vision/name)!=digest:raise ValueError('Original CLIP checksum changed: '+name)
    metrics=json.loads((SAVED_RGB/'metrics.json').read_text())
    full=[v for ds in metrics.values() for v in ds.values()]
    if len(full)!=18 or sum(v['n'] for v in full)!=51164 or not all(v['complete'] for v in full):
        raise ValueError('Retained full RGB accuracy results incomplete')
    records={}
    for split in ('train','test'):
        path=DATA/'ref_data_shuffled'/DATASET/f'{DATASET}_{split}.pth'
        if sha256(path)!=accepted['annotations'][f'{DATASET}/{split}']:
            raise ValueError('Annotation checksum changed')
        records[split]=torch.load(path,map_location='cpu',weights_only=False)
    if len(records['test'])!=REQUESTS:raise ValueError('Expected 2104 test requests')
    names={str(row[0]) for row in records['test']}
    warm=[(i,row) for i,row in enumerate(records['train']) if str(row[0]) not in names][:WARMUP]
    if len(warm)!=WARMUP:raise ValueError('20 independent train warmups unavailable')
    def prepare(split,items):
        return [(dict(dataset=DATASET,split=split,index=i,filename=str(row[0]),caption=str(row[3]),
                      gt_xyxy=baseline.ground_truth(row)), image_path(str(row[0]))) for i,row in items]
    warmup,test=prepare('train',warm),prepare('test',enumerate(records['test']))
    history=[json.loads(line) for line in (SAVED_RGB/DATASET/'test_predictions.jsonl').read_text().splitlines()]
    if len(history)!=REQUESTS:raise ValueError('Historical test predictions incomplete')
    for (identity,_),row in zip(test,history):
        if any(row[k]!=v for k,v in identity.items() if k not in ('dataset','split')):
            raise ValueError('Historical test identity mismatch')
        decoded=native.parse_box(row['response'],row['width'],row['height'])
        if decoded!=row['pred_xyxy'] or abs(iou(decoded,row['gt_xyxy'])-row['iou'])>1e-6:
            raise ValueError('Historical native parser/score mismatch')
    validate_profile_sample(test[0][0])
    return accepted,warmup,test,history


def read_image(path):
    with Image.open(path) as source:return source.convert('RGB')


def infer(runtime,image,path,identity):
    # Direct call of the unchanged original RGB predictor, including per-index seed.
    answer,prompt=runtime(image,identity['caption'],identity['index'])
    return dict(response=answer,prompt=prompt,
        pred_xyxy=native.parse_box(answer,image.width,image.height),original_size=list(image.size))


def image_tensor_parity(runtime,path,image,caption):
    with Image.open(path) as original:reference=original.convert('RGB')
    args=dict(return_tensors='pt',do_resize=True,do_center_crop=False,size=[336,336])
    a=runtime.processor.preprocess(reference,**args)['pixel_values'].half().to(runtime.device)
    b=runtime.processor.preprocess(image,**args)['pixel_values'].half().to(runtime.device)
    if not torch.equal(a,b):raise ValueError('Original RGB preprocessing tensor differs')
    return dict(native_processor_tensor_equal=True,
        tensor_shapes={'pixel_values':list(a.shape)},dtype=str(a.dtype),original_size=list(image.size))


def checkpoint_for_session(diagnostic):
    if not (diagnostic and os.environ.get('FERRET_LOCAL_RELOCATION')=='1'):return MODEL
    # Existing Thermal path-only view uses the EXACT same merged weight files.
    view=ROOT/'checkpoints/ferret-13b-t-zenith'
    old=json.loads((MODEL/'config.json').read_text())
    new=json.loads((view/'config.json').read_text())
    old['mm_vision_tower']=str(ROOT/'checkpoints/clip-vit-large-patch14-336')
    if old!=new:raise ValueError('Diagnostic checkpoint view changes more than the CLIP mount prefix')
    for name in ['tokenizer.model','merge_provenance.json',*json.loads((MODEL/'merge_provenance.json').read_text())['merged_sha256']]:
        if not (MODEL/name).samefile(view/name):raise ValueError('Diagnostic view does not share original file: '+name)
    return view


def iou(pred,gt):return float(box_iou_float32(pred,gt)) if pred is not None else 0.


def parameters(model):
    unique = {id(value): value for value in model.parameters()}
    dtypes = Counter()
    for value in unique.values():
        dtypes[str(value.dtype)] += value.numel()
    total = sum(value.numel() for value in unique.values())
    return dict(total_unique_parameters=total, total_unique_parameters_b=total / 1e9,
                parameters_by_dtype=dict(dtypes), scope='whole native Ferret: CLIP encoder, projector, all Llama layers and registered region modules; unique stored parameters')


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
    print(f'Preflight: Ferret-13B RGB FLIR/test={REQUESTS}; warmup={WARMUP}; batch=1; '
          f'native336 FP16 ferret_v1 sampled1024 temp0.001 index-seeded; GMACs fixed test index0; diagnostic={diagnostic}', flush=True)
    if args.plan_only:
        return
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    if os.environ.get('CUDA_LAUNCH_BLOCKING', '0') not in ('', '0'):
        raise ValueError('Unset CUDA_LAUNCH_BLOCKING for formal efficiency timing')
    allowed = (ROOT / 'runs' / ('efficiency_diagnostics' if diagnostic else 'efficiency_rgb') / 'ferret').resolve()
    output = args.output.resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError(f'Choose a fresh output directory under {allowed}')
    parity = dict(native_constructor_reused=True,native_inference_reused_directly=True,
                  runtime_class='ferret_runtime.FerretRuntime',runtime_sha256=sha256(ROOT/'scripts/ferret_runtime.py'))
    output.mkdir(parents=True, exist_ok=False)
    lock = (output / '.efficiency.lock').open('x')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count = args.diagnostic_limit or REQUESTS
    sources=[Path(__file__),ROOT/'scripts/custom_tasks/ferret_rgb_efficiency.sh',
        ROOT/'scripts/ferret_runtime.py',
        ROOT/'scripts/evaluate_ferret.py',ROOT/'scripts/rgb_efficiency_support.py',
        ROOT/'scripts/rgb_efficiency_single_sample.py',ROOT/'scripts/custom_tasks/ferret.sh']
    atomic_json(output/'protocol.json',dict(
        method='Ferret-13B',modality='RGB',accepted_rgb_root=str(SAVED_RGB),
        accepted_rgb_protocol_sha256=sha256(SAVED_RGB/'protocol.json'),accepted_inference_protocol=accepted,
        environment=packages,source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources},
        native_ast_parity=parity,native_runtime='ferret_runtime.FerretRuntime; original class called directly with PIL RGB, original expression and original split index',
        diagnostic_only=diagnostic,requested_test_size=count,formal_test_size=REQUESTS,
        warmup_requests=WARMUP,batch_size=1,concurrency=1,repetitions=1,
        warmup_policy='first20 train requests with image filenames absent from full FLIR/test',
        execution='load once; warm up once; save all timing/VRAM; same model profiles fixed index0; no reload or extra warmup',
        timing='original decoded RGB and verbatim expression through native CLIP processor/tokenization/Ferret generate/first-box parser; CUDA sync; disk/IoU/serialization excluded',
        nvml_target_interval_ms=10,nvml_process_enforcement=False,gmac_workload=PROFILE_POLICY,
        gmac_policy='single-sample PARTIAL supported matrix/conv ops; 1GMAC=1e9MAC; 1MAC=2FLOPs; not test-set mean'))
    sampler = NvmlSampler()
    sampler_closed = False
    stage = 'startup'
    try:
        sampler.start()
        torch.cuda.set_device('cuda:0')
        start = time.perf_counter()
        checkpoint=checkpoint_for_session(diagnostic)
        runtime = Runtime(checkpoint, 'cuda:0')
        if not set(map(id,runtime.model.get_vision_tower().parameters())).issubset(set(map(id,runtime.model.parameters()))):
            raise ValueError('Vision parameters absent from whole-model parameter count')
        loading = dict(model_class=type(runtime.model).__name__,model_dtype=str(runtime.model.dtype),
            checkpoint=str(checkpoint),original_checkpoint=str(MODEL),
            checkpoint_relocation_only=checkpoint!=MODEL,
            native_loader='unchanged FerretRuntime/load_pretrained_model; original native loading semantics',
            generation=accepted['generation'],seed_policy=accepted['seed_policy'])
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
                                                   if row.get(key) != old.get(key)]
                                                   for key in ('response', 'pred_xyxy')})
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
                           if any(row.get(key) != old.get(key) for key in ('response', 'pred_xyxy'))])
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
