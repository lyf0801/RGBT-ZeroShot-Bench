#!/usr/bin/env python3
"""One model service / one warmup / full RGB timing / native in-service single-request MAC analysis."""
import argparse
import asyncio
import base64
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
import evaluate_egm as baseline
from egm_protocol import PROMPT_TEMPLATE,SAMPLING,parse_box,scale_bbox
from egm8b_rgb_efficiency_runtime import Runtime,encode_original,trace_macs
from rexseek_resume import append_row
from rgb_efficiency_single_sample import PROFILE_POLICY,validate_profile_sample,single_sample_summary
from rgb_efficiency_support import NvmlSampler,atomic_json,timing_summary
from verify_mllm_zero_shot import box_iou_float32

SAVED=ROOT/'runs/custom_official_rgb/egm8b/full'
DATA=ROOT.parent/'dataset_and_pretrain_model/datasets/VG'
MODEL=ROOT/'checkpoints/egm-8b'
DATASET='rgbtvg_flir'
PINNED={'torch':'2.8.0','transformers':'4.57.1','sglang':'0.5.5','openai':'2.6.1','flashinfer-python':'0.5.0'}
sha=baseline.sha256_file


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def environment(diagnostic):
    import transformers,sglang
    packages={name:importlib.metadata.version(name) for name in PINNED}
    if packages!=PINNED or torch.__version__!='2.8.0+cu128':raise ValueError(f'Native EGM dependencies changed: {packages}')
    imported={name:Path(module.__file__).resolve() for name,module in [('torch',torch),('transformers',transformers),('sglang',sglang)]}
    site=(ROOT/'.venvs/egm/lib/python3.12/site-packages').resolve()
    if not all(path.is_relative_to(site) for path in imported.values()):raise ValueError('Import only native dedicated EGM packages')
    expected=ROOT/'.venvs/egm/bin/python'
    if Path(sys.executable).absolute()!=expected:
        if not diagnostic or Path(sys.executable).absolute()!=ROOT/'.venvs/egm_t_zenith/bin/python':
            raise ValueError('Use .venvs/egm/bin/python for EGM timing runs')
    return dict(packages=packages,python=sys.version,executable=sys.executable,
        imported_files={name:str(path) for name,path in imported.items()},cuda=torch.version.cuda,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        relocation_wrapper_used=Path(sys.executable).absolute()!=expected)


def image_path(name):
    p=DATA/'image_data/rgbtvg/rgbtvg-images/all/rgb'/name
    if p.is_file():return p
    resolved=Path(os.path.realpath(p));old=Path('../..')
    if resolved.is_relative_to(old):
        mapped=ROOT.parents[1]/resolved.relative_to(old)
        if mapped.is_file():return mapped
    raise FileNotFoundError(p)


def workload():
    accepted=read(SAVED/'protocol.json')
    if (accepted['model']!='nvidia/EGM-8B (final RL)' or not accepted['rgb_only']
            or accepted['record_limit'] is not None or accepted['seed']!=42
            or accepted['prompt']!=PROMPT_TEMPLATE
            or accepted['generation']!=dict(SAMPLING,max_tokens=4096)):
        raise ValueError('Retained RGB EGM inference protocol differs')
    for name,expected in accepted['official_eval_sources'].items():
        if sha(ROOT/name)!=expected:raise ValueError(f'Original author source changed: {name}')
    if read(MODEL/'integrity_verified.json')!=accepted['checkpoint_integrity']:raise ValueError('Native weight manifest changed')
    if sha(MODEL/'chat_template.jinja')!=accepted['chat_template']['sha256']:raise ValueError('Chat template changed')
    if read(MODEL/'preprocessor_config.json')!=accepted['processor_config']:raise ValueError('Native processor changed')
    files=set(read(MODEL/'model.safetensors.index.json')['weight_map'].values())
    if not files<=set(accepted['checkpoint_integrity']['sha256']):raise ValueError('Incomplete checkpoint provenance')
    for name in files:
        if not (MODEL/name).is_file():raise FileNotFoundError(MODEL/name)
    records={};metrics=read(SAVED/'metrics.json')
    allmetrics=[v for ds in metrics.values() for v in ds.values()]
    if len(allmetrics)!=18 or sum(v['n'] for v in allmetrics)!=51164:raise ValueError('Retained full RGB results incomplete')
    annotations={}
    for split in ['train','test']:
        p=DATA/'ref_data_shuffled'/DATASET/f'{DATASET}_{split}.pth'
        annotations[split]=sha(p)
        if annotations[split]!=metrics[DATASET][split]['annotation_sha256']:raise ValueError('FLIR annotation changed')
        records[split]=torch.load(p,map_location='cpu',weights_only=False)
    if len(records['test'])!=2104:raise ValueError('Expected2104 test requests')
    names={str(row[0]) for row in records['test']}
    warm=[(i,row) for i,row in enumerate(records['train']) if str(row[0]) not in names][:20]
    if len(warm)!=20:raise ValueError('20 image-disjoint warmups unavailable')
    def prepare(split,items):
        output=[]
        for i,row in items:
            x,y,w,h=map(int,row[2]);caption=str(row[3])
            identity=dict(dataset=DATASET,split=split,index=i,filename=str(row[0]),caption=caption,
                gt_xyxy=[x,y,x+w,y+h],prompt=PROMPT_TEMPLATE.format(sent=caption))
            output.append((identity,image_path(str(row[0]))))
        return output
    warmup,test=prepare('train',warm),prepare('test',enumerate(records['test']))
    history=rows(SAVED/DATASET/'test_predictions.jsonl')
    if len(history)!=2104:raise ValueError('Retained FLIR/test predictions incomplete')
    for (identity,_),row in zip(test,history):
        if any(row[k]!=v for k,v in identity.items() if k not in ['dataset','split','prompt']):raise ValueError('Saved identity mismatch')
        coords,route=parse_box(row['raw_answer'])
        pred=scale_bbox(coords,row['width'],row['height']) if coords is not None else None
        if pred!=row['pred_xyxy'] or coords!=row['normalized_box'] or route!=row['parse_route']:raise ValueError('Native parser differs')
        if abs(iou(pred,row['gt_xyxy'])-row['iou'])>1e-6:raise ValueError('Saved IoU differs')
    validate_profile_sample(test[0][0])
    return accepted,annotations,warmup,test,history


def iou(pred,gt):return float(box_iou_float32(pred,gt)) if pred is not None else 0.

def prepare_delivery(path):
    # Preserve original JPEG/PNG bytes; do not transcode before native processor.
    encoded=encode_original(path)
    with Image.open(path) as image:w,h=image.size
    return encoded,w,h

async def infer(runtime,identity,path,encoded,w,h):
    result=await runtime.infer(path,encoded,identity['caption'])
    coords=result['normalized_box']
    return dict(result,pred_xyxy=scale_bbox(coords,w,h) if coords is not None else None)

def progress(stage,n,total,started):
    if n%20==0 or n==total:print(f'{stage}: {n}/{total} elapsed={time.perf_counter()-started:.1f}s',flush=True)

def observation(info):
    states=info['internal_states']
    if len(states)!=1:raise ValueError('Efficiency requires native TP1/DP1 single model worker')
    return states[0]['rgb_efficiency_observation']

async def run(args):
    diagnostic=args.plan_only or args.diagnostic_limit is not None
    env=environment(diagnostic)
    accepted,annotations,warmup,test,history=workload()
    print(f'Preflight: EGM RGB FLIR/test=2104; warmup=20; batch=1; native SGLang0.5.5 auto/FP16 seed42; GMACs fixed index0; diagnostic={diagnostic}',flush=True)
    if args.plan_only:return
    if torch.cuda.device_count()!=1:raise ValueError('Expose exactly one GPU')
    if os.environ.get('CUDA_LAUNCH_BLOCKING','0') not in ['','0']:raise ValueError('Unset CUDA_LAUNCH_BLOCKING for timing')
    base=ROOT/'runs'/('efficiency_diagnostics' if diagnostic else 'efficiency_rgb')/'egm8b'
    output=args.output.resolve()
    if output==base.resolve() or not output.is_relative_to(base.resolve()):raise ValueError(f'Use a fresh output under {base}')
    output.mkdir(parents=True,exist_ok=False)
    lock=(output/'.efficiency.lock').open('x');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    count=args.diagnostic_limit or 2104
    files=['scripts/evaluate_egm8b_rgb_efficiency.py','scripts/egm8b_rgb_efficiency_runtime.py',
        'scripts/egm8b_rgb_efficiency_service.py','scripts/custom_tasks/egm8b_rgb_efficiency.sh',
        'scripts/evaluate_egm.py','scripts/egm_protocol.py','scripts/custom_tasks/egm8b.sh',
        'scripts/rgb_efficiency_support.py','scripts/rgb_efficiency_single_sample.py']
    atomic_json(output/'protocol.json',dict(method='EGM-8B',modality='RGB',diagnostic_only=diagnostic,
        accepted_rgb_root=str(SAVED),accepted_rgb_protocol_sha256=sha(SAVED/'protocol.json'),accepted_inference_protocol=accepted,
        environment=env,source_sha256={n:sha(ROOT/n) for n in files},annotations_sha256=annotations,
        requested_test_size=count,formal_test_size=2104,warmup_requests=20,batch_size=1,concurrency=1,repetitions=1,
        warmup_policy='first20 train requests whose image filenames are absent from ALL2104test',
        execution='one benchmark client session and ONE native persistent SGLang model service; warmup once, save timing then same service profiles fixed request; no reload/extra warmup',
        timing='original base64 bytes already delivered in client; includes HTTP/native processor/generation/native parser/remap; disk/IoU/serialization excluded; response CPU completion synchronizes model output',
        cache_policy='unchanged native radix/multimodal caching throughout warmup and timing; flush_cache runs after saving timings and before profiling one request',
        nvml_target_interval_ms=10,nvml_process_enforcement=False,gmac_workload=PROFILE_POLICY,
        gmac_policy='native SGLang profiler shapes; partial mm/bmm/addmm only; graph/custom fused kernels excluded; never full or dataset average',
        service_observation='get_server_info adds observational parameter and CUDA memory metrics; no model/processor/sampler method changed'))
    sampler=NvmlSampler();closed=False;stage='startup'
    try:
        sampler.start();started=time.perf_counter()
        async with Runtime(MODEL,output) as runtime:
            info=await runtime.info();obs=observation(info)
            historical_info=read(SAVED.with_suffix('.server_info.json'))
            for key in ['dtype','tp_size','dp_size','mem_fraction_static','random_seed','disable_radix_cache',
                        'cuda_graph_max_bs','disable_cuda_graph','attention_backend','sampling_backend',
                        'chunked_prefill_size','max_prefill_tokens','enable_deterministic_inference',
                        'disable_fast_image_processor','page_size','kv_cache_dtype']:
                if info.get(key)!=historical_info.get(key):raise ValueError(f'Native RGB server setting differs: {key}: {historical_info.get(key)} -> {info.get(key)}')
            atomic_json(output/'server_info.json',info)
            execution=dict(pid=os.getpid(),service_pid=runtime.process.pid,worker_pid=obs['worker_pid'],
                model_instance_id=obs['model_instance_id'],model_load_count=1,warmup_requests=20,diagnostic_only=diagnostic)
            atomic_json(output/'runtime.json',dict(execution,startup_seconds=time.perf_counter()-started,
                parameters=obs['parameters'],environment=env,command=runtime.command,
                gpu=torch.cuda.get_device_name(0),gpu_uuid=sampler.uuid))
            stage='warmup';sampler.set_phase(stage);started=time.perf_counter()
            with (output/'warmup.jsonl').open('x') as stream:
                for n,(identity,path) in enumerate(warmup,1):
                    encoded,w,h=prepare_delivery(path)
                    result=await infer(runtime,identity,path,encoded,w,h)
                    append_row(stream,dict(identity,**result,width=w,height=h))
                    progress(stage,n,20,started)
            stage='measured';before=await runtime.info(reset_token='timed_pass_start')
            if observation(before)['reset_peak_token']!='timed_pass_start':raise ValueError('Worker CUDA memory reset not acknowledged')
            sampler.set_phase(stage);started=time.perf_counter();measured=[]
            with (output/'measure_requests.jsonl').open('x') as stream:
                for n,(identity,path) in enumerate(test[:count],1):
                    encoded,w,h=prepare_delivery(path)
                    begin=time.perf_counter_ns()
                    result=await infer(runtime,identity,path,encoded,w,h)
                    elapsed=(time.perf_counter_ns()-begin)/1e9
                    row=dict(identity,**result,width=w,height=h,request_seconds=elapsed,
                        image_bytes_sha256=hashlib.sha256(base64.b64decode(encoded)).hexdigest(),
                        iou=iou(result['pred_xyxy'],identity['gt_xyxy']))
                    append_row(stream,row);measured.append(row);progress(stage,n,count,started)
            wall=time.perf_counter()-started;sampler.set_phase('measure_finished');sampler.stop()
            memory=sampler.summary()
            with (output/'measure_nvml_samples.jsonl').open('x') as stream:
                stream.writelines(json.dumps(row)+'\n' for row in sampler.samples);stream.flush();os.fsync(stream.fileno())
            sampler.close();closed=True
            endinfo=await runtime.info();after=observation(endinfo)
            if any(after[k]!=obs[k] for k in ['worker_pid','model_instance_id']):raise ValueError('Native model service changed')
            summary=timing_summary(measured)
            summary.update(execution,complete_formal_result=not diagnostic and not memory['sampling_errors'],
                stage_wall_seconds=wall,nvml=memory,
                pytorch_peak_memory=dict(allocated_bytes=after['peak_allocated_bytes'],reserved_bytes=after['peak_reserved_bytes'],scope='actual native GPU model worker; includes engine preallocated KV/CUDA graphs'),
                historical_rgb_differences={key:[i for i,(row,old) in enumerate(zip(measured,history)) if row.get(key)!=old.get(key)] for key in ['raw_answer','pred_xyxy']})
            atomic_json(output/'measure_summary.json',summary)
            print(f'Saved timing/VRAM before GMACs: {output/"measure_summary.json"}',flush=True)
            stage='profile'
            await runtime.post('/flush_cache')
            cache_clear=observation(await runtime.info(clear_visual_token='profile_start'))
            if cache_clear['clear_visual_cache_token']!='profile_start' or cache_clear['visual_cache_clear']['entries_after']!=0:
                raise ValueError('Native visual cache clearing was not acknowledged')
            atomic_json(output/'profile_cache_clear.json',cache_clear)
            trace=output/'native_profile';trace.mkdir()
            await runtime.post('/start_profile',dict(output_dir=str(trace),activities=['CPU','GPU'],with_stack=False,record_shapes=True))
            identity,path=test[0];validate_profile_sample(identity)
            encoded,w,h=prepare_delivery(path);started=time.perf_counter()
            result=await infer(runtime,identity,path,encoded,w,h)
            await runtime.post('/stop_profile')
            count_result=trace_macs(trace)
            row=dict(identity,**result,**count_result,width=w,height=h,
                generated_tokens=(result.get('usage') or {}).get('completion_tokens'),
                input_tokens=(result.get('usage') or {}).get('prompt_tokens'))
            with (output/'profile_requests.jsonl').open('x') as stream:append_row(stream,row)
            final=observation(await runtime.info())
            if any(final[k]!=obs[k] for k in ['worker_pid','model_instance_id']):raise ValueError('Profile used a different service model')
            compute=single_sample_summary([row])
            compute.update(execution,complete_formal_result=not diagnostic and compute['complete_workload'],
                stage_wall_seconds=time.perf_counter()-started,cache_flushed_before_profile=True,
                native_visual_cache_clear=cache_clear['visual_cache_clear'],
                native_profile_trace_files=count_result['native_profile_trace_files'],
                profile_prediction_differs_from_measure=any(row[k]!=measured[0][k] for k in ['raw_answer','pred_xyxy']),
                coverage_note=count_result['coverage_note'])
            atomic_json(output/'profile_summary.json',compute)
            print('profile: 1/1; saved single-sample PARTIAL GMACs '+str(output/'profile_summary.json'),flush=True)
    except BaseException as error:
        atomic_json(output/f'{stage}_failure.json',dict(error=repr(error),traceback=traceback.format_exc(),complete_formal_result=False))
        raise
    finally:
        if not closed:
            try:sampler.stop()
            finally:sampler.close()
        lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--plan-only',action='store_true')
    group.add_argument('--diagnostic-limit',type=int,choices=range(1,21))
    asyncio.run(run(parser.parse_args()))

if __name__=='__main__':main()
