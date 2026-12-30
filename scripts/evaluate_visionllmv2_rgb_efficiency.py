#!/usr/bin/env python3
"""Measure VisionLLMv2 official RGB REC efficiency on FLIR/test."""
import argparse, hashlib, importlib.metadata, json, os, sys, time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['VISIONLLMV2_GROUNDING_ONLY']='1'
sys.path[:0]=[str(ROOT/'vendor/VisionLLM/VisionLLMv2'),str(ROOT/'scripts'),str(ROOT)]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE,single_sample_summary,validate_profile_sample
from rgb_efficiency_support import NvmlSampler,atomic_json,timing_summary
from verify_mllm_zero_shot import box_iou_float32
from visionllmv2_protocol import prepare_inputs,select_box,official_postprocessor
DATA=ROOT.parent/'dataset_and_pretrain_model/datasets/VG';CHECKPOINT=ROOT/'checkpoints/visionllmv2';DATASET='rgbtvg_flir';REQUESTS=2104;WARMUPS=20
REVISION='d8f7d65a38b6ba68d0317b6bfdd54ef210a70650';MAC_OPERATORS={'aten::mm','aten::bmm','aten::addmm','aten::conv2d'}
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def jsonable(v):
 if isinstance(v,dict):return {str(k):jsonable(x) for k,x in v.items()}
 if isinstance(v,(set,frozenset)):return sorted(jsonable(x) for x in v)
 if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
 if hasattr(v,'item') and callable(v.item):
  try:return v.item()
  except Exception:pass
 return v
def image_path(n):
 p=DATA/'image_data/rgbtvg/rgbtvg-images/all/rgb'/str(n)
 if p.is_file():return p
 if p.is_symlink():
  t=os.readlink(p);prefix='../../'
  if t.startswith(prefix):
   q=ROOT.parents[1]/t[len(prefix):]
   if q.is_file():return q
 raise FileNotFoundError(p)
def gt(r):
 x,y,w,h=map(float,r[2]);return [x,y,x+w,y+h]
def profops(trace):
 c,o,z=Counter(),Counter(),Counter()
 for e in trace.key_averages():
  f=int(getattr(e,'flops',0) or 0)
  if f and e.key in MAC_OPERATORS:c[e.key]+=f
  elif f:o[e.key]+=f
  else:z[e.key]+=int(e.count)
 m=sum(c.values())/2
 return dict(status='partial' if m else 'no_supported_mac_estimate',gmacs=m/1e9 if m else None,gflops=2*m/1e9 if m else None,counted_mac_operators=sorted(MAC_OPERATORS),profiler_flops_by_operator=dict(c),profiler_non_mac_flops_by_operator=dict(o),profiler_ops_without_flop_estimate=dict(z))
def plan():
 trp=split_path(DATA/'ref_data_shuffled',DATASET,'train');tep=split_path(DATA/'ref_data_shuffled',DATASET,'test');tr=torch.load(trp,map_location='cpu',weights_only=False);te=torch.load(tep,map_location='cpu',weights_only=False)
 if len(te)!=REQUESTS:raise ValueError(f'Expected {REQUESTS}, found {len(te)}')
 names={str(r[0]) for r in te};warm=[(i,r) for i,r in enumerate(tr) if str(r[0]) not in names][:WARMUPS]
 for _,r in warm+list(enumerate(te)):
  image_path(r[0]);
  if not str(r[3]).strip():raise ValueError('Empty expression')
 return trp,tep,warm,list(enumerate(te))
class Runtime:
 def __init__(self):
  from transformers import AutoTokenizer,CLIPImageProcessor
  from visionllmv2.model.configuration_visionllmv2 import VisionLLMv2Config
  from visionllmv2.model.modeling_visionllmv2 import VisionLLMv2Model
  from visionllmv2.util.misc import dict_to_cuda
  cfg_data=json.loads((CHECKPOINT/'config.json').read_text());cfg_data.update(use_unipose=False,use_sd=False,use_ip2p=False);cfg=VisionLLMv2Config(**cfg_data);cfg.pretrained_vl_bridge=None;cfg.llm_config._flash_attn_2_enabled=True
  self.model,self.loading=VisionLLMv2Model.from_pretrained(CHECKPOINT,config=cfg,torch_dtype=torch.bfloat16,local_files_only=True,low_cpu_mem_usage=True,output_loading_info=True);self.tokenizer=AutoTokenizer.from_pretrained(CHECKPOINT,local_files_only=True,use_fast=False,model_max_length=4096,padding_side='right',add_eos_token=False);self.model.init_special_token_ids(self.tokenizer);self.model=self.model.cuda().eval();self.processor=CLIPImageProcessor.from_pretrained(CHECKPOINT,local_files_only=True);self.dict_to_cuda=dict_to_cuda;self.post=official_postprocessor();self.count=0
 def request(self,r,index,timed=False,profile=False):
  batch,geo=prepare_inputs(image_path(r[0]),str(r[3]),self.tokenizer,self.processor,self.model.num_embs)
  start=time.perf_counter_ns() if timed else None
  def infer():
   with torch.inference_mode():out=self.model(**self.dict_to_cuda(batch),return_dict=True)
   width,height=geo['original_size'];return out,select_box(out,width,height,self.post),geo
  if profile:
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True,record_shapes=False,profile_memory=False) as tr:out,res,geo=infer();torch.cuda.synchronize()
   comp=profops(tr)
  else:out,res,geo=infer();torch.cuda.synchronize();comp={}
  self.count+=1;g=gt(r);row=dict(index=index,split='test',filename=str(r[0]),caption=str(r[3]),width=geo['original_size'][0],height=geo['original_size'][1],gt_xyxy=g,iou=float(box_iou_float32(res['pred_xyxy'],g)) if res['pred_xyxy'] is not None else 0.,**res,geometry=geo,**comp)
  if timed:row['request_seconds']=(time.perf_counter_ns()-start)/1e9
  return row
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--smoke-only',action='store_true');a=p.parse_args();trp,tep,warm,test=plan();print(f'Preflight: VisionLLMv2 RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; official dynamic336x4 + detection1333/800 + BF16 forward/top1; fixed GMAC sample=test index0',flush=True)
 if a.check_only:return
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
 out=a.output.resolve();allowed=(ROOT/'runs/efficiency_rgb/visionllmv2').resolve()
 if out==allowed or not out.is_relative_to(allowed):raise ValueError('Output must be a fresh child under '+str(allowed))
 out.mkdir(parents=True,exist_ok=False);atomic_json(out/'protocol.json',dict(method='VisionLLMv2 official RGB efficiency',modality='RGB',revision=REVISION,preprocessing='official dynamic_preprocess 336 max_num4 + CLIP processor; detection imrescale 1333/800',forward='official REC question/answer template, one forward only',selection='official post_process_det_gdino topk1 threshold0',precision='BF16 no quantization',execution='one native model; 20 disjoint train warmups; full FLIR/test; fixed test index0 GMAC',warmup_count=WARMUPS,test_count=REQUESTS,gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',annotations={'train':sha(trp),'test':sha(tep)},checkpoint_sha256=sha(CHECKPOINT/'integrity_verified.json'),environment={n:importlib.metadata.version(n) for n in ('torch','transformers','mmcv','timm','peft')}))
 selected=test[:2] if a.smoke_only else test;sampler=NvmlSampler();closed=False
 try:
  sampler.start();rt=Runtime();params=sum(x.numel() for x in rt.model.parameters());info=dict(model_load_count=1,model_request_count=0,parameter_count=params,parameter_count_b=params/1e9,gpu=torch.cuda.get_device_name(0),gpu_uuid=sampler.uuid,loading=jsonable(rt.loading));atomic_json(out/'runtime.json',info);sampler.set_phase('warmup')
  with (out/'warmup.jsonl').open('x') as f:
   for i,r in warm:rt.request(r,i);f.write(json.dumps({'index':i,'filename':str(r[0]),'phase':'warmup'})+'\n')
  sampler.set_phase('measure');rows=[];start=time.perf_counter()
  with (out/'measure_requests.jsonl').open('x') as f:
   for done,(i,r) in enumerate(selected,1):
    row=rt.request(r,i,timed=True);rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
    if done%20==0 or done==len(selected):print(f'FLIR/test {done}/{len(selected)} Acc50={100*sum(x["iou"]>=.5 for x in rows)/done:.2f} Acc70={100*sum(x["iou"]>=.7 for x in rows)/done:.2f} invalid={sum(x["pred_xyxy"] is None for x in rows)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
  sampler.stop();nv=sampler.summary();sampler.close();closed=True;info['model_request_count']=rt.count;s=timing_summary(rows);s.update(info,complete_formal_result=(not a.smoke_only and len(rows)==REQUESTS),pytorch_peak_memory={'allocated_bytes':torch.cuda.max_memory_allocated(0),'reserved_bytes':torch.cuda.max_memory_reserved(0)},nvml=nv);atomic_json(out/'measure_summary.json',s)
  sampler=NvmlSampler();sampler.start();sampler.set_phase('profile');validate_profile_sample({'index':0,'split':'test','filename':str(test[0][1][0]),'caption':str(test[0][1][3])});pr=rt.request(test[0][1],0,profile=True);sampler.stop();pnv=sampler.summary();sampler.close();closed=True;pr.update(info,model_reused=True,model_reloaded=False,extra_warmup=False,fixed_sample=PROFILE_SAMPLE,nvml=pnv,prediction_equal={k:pr.get(k)==rows[0].get(k) for k in ('pred_xyxy','selected_query')});ps=single_sample_summary([pr]);ps.update(pr);atomic_json(out/'profile_summary.json',ps)
  if a.smoke_only:
   if not all(pr['prediction_equal'].values()) or not ps['successfully_traced']:raise RuntimeError('VisionLLMv2 smoke mismatch/profile failure')
   atomic_json(out/'smoke_summary.json',dict(passed=True,diagnostic_only=True,timed_requests=len(rows),warmup_requests=len(warm),model_load_count=1,same_model_instance=True,gmacs=pr.get('gmacs')));print('VisionLLMv2 GPU smoke passed',flush=True)
 finally:
  if not closed:
   try:sampler.stop()
   finally:sampler.close()
if __name__=='__main__':main()
