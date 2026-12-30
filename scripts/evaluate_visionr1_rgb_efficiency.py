#!/usr/bin/env python3
"""Measure Vision-R1-7B official RGB REC efficiency on FLIR/test."""
import argparse, hashlib, importlib.metadata, json, os, time
from collections import Counter
from pathlib import Path
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from rgb_efficiency_single_sample import PROFILE_SAMPLE,single_sample_summary,validate_profile_sample
from rgb_efficiency_support import NvmlSampler,atomic_json,timing_summary
from visionr1_protocol import build_prompt,parse_response
from verify_mllm_zero_shot import box_iou_float32
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT.parent/'dataset_and_pretrain_model/datasets/VG';CHECKPOINT=ROOT/'checkpoints/vision-r1';DATASET='rgbtvg_flir';REQUESTS=2104;WARMUPS=20;MAC_OPERATORS={'aten::mm','aten::bmm','aten::addmm','aten::conv2d'}
def jsonable(v):
 if isinstance(v,dict):return {str(k):jsonable(x) for k,x in v.items()}
 if isinstance(v,(set,frozenset)):return sorted(jsonable(x) for x in v)
 if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
 if hasattr(v,'item') and callable(v.item):
  try:return v.item()
  except Exception:pass
 return v
def package_version(name):
 try:return importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:
  module=__import__(name.replace('-','_'));return getattr(module,'__version__','unknown')
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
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
def profops(tr):
 c,o,z=Counter(),Counter(),Counter()
 for e in tr.key_averages():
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
  torch.manual_seed(20);torch.cuda.manual_seed_all(20);self.processor=AutoProcessor.from_pretrained(str(CHECKPOINT),use_fast=True,min_pixels=28*28,max_pixels=12800*28*28,local_files_only=True);loaded=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(CHECKPOINT),torch_dtype='auto',device_map={'':'cuda:0'},local_files_only=True,output_loading_info=True);self.model,self.loading=loaded;bad={k:v for k,v in self.loading.items() if k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') and v};
  if bad:raise RuntimeError('Vision-R1 checkpoint loading mismatch: '+str(bad))
  self.model.eval();self.count=0
 def request(self,r,index,timed=False,profile=False):
  p=image_path(r[0]);
  with Image.open(p) as im:w,h=im.size
  msgs=[{'role':'user','content':[{'type':'image','image':str(p)},{'type':'text','text':build_prompt(str(r[3]))}]}];prompt=self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True);imgs,_=process_vision_info(msgs);inputs=self.processor(text=[prompt],images=imgs,padding=True,return_tensors='pt').to(self.model.device);iw=int(inputs['image_grid_thw'][0][2])*self.processor.image_processor.patch_size;ih=int(inputs['image_grid_thw'][0][1])*self.processor.image_processor.patch_size;start=time.perf_counter_ns() if timed else None
  def infer():
   out=self.model.generate(**inputs,use_cache=True,max_new_tokens=1024);ids=out[:,inputs.input_ids.shape[1]:];resp=self.processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0];return out,resp,parse_response(resp,w,h,iw,ih)
  if profile:
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True,record_shapes=False,profile_memory=False) as tr:out,resp,res=infer();torch.cuda.synchronize()
   comp=profops(tr)
  else:out,resp,res=infer();torch.cuda.synchronize();comp={}
  self.count+=1;g=gt(r);row=dict(index=index,split='test',filename=str(r[0]),caption=str(r[3]),input_phrase=str(r[3]),width=w,height=h,input_width=iw,input_height=ih,prompt=build_prompt(str(r[3])),response=resp,response_token_ids=out[0].cpu().tolist(),gt_xyxy=g,iou=float(box_iou_float32(res['pred_xyxy'],g)) if res['pred_xyxy'] is not None else 0.,**res,**comp)
  if timed:row['request_seconds']=(time.perf_counter_ns()-start)/1e9
  return row
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--smoke-only',action='store_true');a=p.parse_args();trp,tep,warm,test=plan();print(f'Preflight: Vision-R1-7B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; official processor/use_fast/min_pixels/max_pixels/BF16-greedy1024; fixed GMAC sample=test index0',flush=True)
 if a.check_only:return
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
 out=a.output.resolve();allowed=(ROOT/'runs/efficiency_rgb/visionr1').resolve()
 if out==allowed or not out.is_relative_to(allowed):raise ValueError('Output must be fresh under '+str(allowed))
 out.mkdir(parents=True,exist_ok=False);atomic_json(out/'protocol.json',dict(method='Vision-R1-7B official RGB efficiency',modality='RGB',prompt=build_prompt('{expression}'),preprocessing='official AutoProcessor use_fast=True min_pixels=28^2 max_pixels=12800*28^2 + process_vision_info',generation={'max_new_tokens':1024,'seed':20},parsing='official pixel output mapped by actual image_grid_thw*patch_size',execution='one model; 20 disjoint train warmups; full FLIR/test; fixed test index0 GMAC',warmup_count=WARMUPS,test_count=REQUESTS,gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',annotations={'train':sha(trp),'test':sha(tep)},checkpoint_sha256=sha(CHECKPOINT/'integrity_verified.json'),environment={n:package_version(n) for n in ('torch','transformers','qwen-vl-utils')}))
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
  sampler=NvmlSampler();sampler.start();sampler.set_phase('profile');validate_profile_sample({'index':0,'split':'test','filename':str(test[0][1][0]),'caption':str(test[0][1][3])});pr=rt.request(test[0][1],0,profile=True);sampler.stop();pnv=sampler.summary();sampler.close();closed=True;pr.update(info,model_reused=True,model_reloaded=False,extra_warmup=False,fixed_sample=PROFILE_SAMPLE,nvml=pnv,prediction_equal={k:pr.get(k)==rows[0].get(k) for k in ('response','pred_xyxy','coordinate_indices')});ps=single_sample_summary([pr]);ps.update(pr);atomic_json(out/'profile_summary.json',ps)
  if a.smoke_only:
   if not all(pr['prediction_equal'].values()) or not ps['successfully_traced']:raise RuntimeError('Vision-R1 smoke mismatch/profile failure')
   atomic_json(out/'smoke_summary.json',dict(passed=True,diagnostic_only=True,timed_requests=len(rows),warmup_requests=len(warm),model_load_count=1,same_model_instance=True,gmacs=pr.get('gmacs')));print('Vision-R1 GPU smoke passed',flush=True)
 finally:
  if not closed:
   try:sampler.stop()
   finally:sampler.close()
if __name__=='__main__':main()
