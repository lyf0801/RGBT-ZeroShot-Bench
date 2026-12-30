#!/usr/bin/env python3
"""Measure RealVLG-R1-GSPO-Bbox-3B RGB efficiency on FLIR/test."""
import argparse
from collections import Counter
import importlib.metadata, json, math, os, re, sys, time, traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from qwen_rec_io import image_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE,single_sample_summary,validate_profile_sample
from rgb_efficiency_support import NvmlSampler,atomic_json,timing_summary
from verify_mllm_zero_shot import box_iou_float32

DATA=ROOT.parent/'dataset_and_pretrain_model/datasets/VG'; CHECKPOINT=ROOT/'checkpoints/realvlgr1-gspo-bbox-3b'
HISTORY=ROOT/'runs/custom_official_rgb/realvlgr1/full'; ACCEPTED=HISTORY/'protocol.json'; DATASET='rgbtvg_flir'; REQUESTS=2104; WARMUPS=20
REVISION='b1a3bf631285d3bf5bdaef90d8de07f1bb2bacc0'
EXPECTED={'torch':'2.8.0','transformers':'4.57.0','qwen-vl-utils':'0.0.14','accelerate':'1.11.0'}
PROMPT=('Predict the bounding box of the referred object in the image based on the instruction: "{expression}". '
        'First output the thinking process in <think></think> tags and then output the final answer in <answer></answer> tags. '
        'Follow the format: <think>thinking</think>\n<answer>(x_min,y_min),(x_max,y_max)</answer>')
MAC_OPERATORS={'aten::mm','aten::bmm','aten::addmm','aten::conv2d'}

def sha256(path):
 import hashlib
 h=hashlib.sha256();
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
 return h.hexdigest()
def gt_box(r):
 x,y,w,h=map(int,r[2]); return [x,y,x+w,y+h]
def read_jsonl(p):
 raw=Path(p).read_bytes()
 if raw and not raw.endswith(b'\n'): raise ValueError('Incomplete JSONL: '+str(p))
 return [json.loads(x) for x in raw.splitlines()]
def parse_box(text):
 answer=re.search(r'<answer>(.*?)</answer>',text,re.S); content=answer.group(1).strip() if answer else text.strip(); content=re.sub(r'\s+',' ',content)
 m=re.search(r'\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?\s*[,，]\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?',content)
 if not m:return None,'no_official_answer_box'
 v=list(map(float,m.groups()))
 if not all(math.isfinite(x) for x in v):return None,'nonfinite_coordinates'
 if v[2]<=v[0] or v[3]<=v[1]:return None,'degenerate_box'
 return v,None
def profile_ops(trace):
 c,o,z=Counter(),Counter(),Counter()
 for e in trace.key_averages():
  f=int(getattr(e,'flops',0) or 0)
  if f and e.key in MAC_OPERATORS:c[e.key]+=f
  elif f:o[e.key]+=f
  else:z[e.key]+=int(e.count)
 m=sum(c.values())/2
 return dict(status='partial' if m else 'no_supported_mac_estimate',gmacs=m/1e9 if m else None,gflops=2*m/1e9 if m else None,counted_mac_operators=sorted(MAC_OPERATORS),profiler_flops_by_operator=dict(c),profiler_non_mac_flops_by_operator=dict(o),profiler_ops_without_flop_estimate=dict(z))
def env():
 v={n:importlib.metadata.version(n) for n in EXPECTED}
 if v!=EXPECTED or torch.__version__.split('+',1)[0]!=EXPECTED['torch']:raise ValueError(f'RealVLG environment mismatch: {v}, torch={torch.__version__}')
 import transformers
 return dict(packages=v,python=sys.executable,torch=torch.__version__,torch_file=torch.__file__,transformers_file=transformers.__file__,cuda=torch.version.cuda,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
def load_plan():
 accepted=json.loads(ACCEPTED.read_text()); integ=json.loads((CHECKPOINT/'integrity_verified.json').read_text())
 if accepted.get('model')!='cslinfeili/RealVLG-R1_GSPO_Bbox_3B' or accepted.get('revision')!=REVISION:raise ValueError('RealVLG accepted model differs')
 for k,v in [('prompt',PROMPT),('generation',dict(do_sample=False,use_cache=True,max_new_tokens=512)),('precision','BF16'),('attention','official flash_attention_2')]:
  if accepted.get(k)!=v:raise ValueError('RealVLG accepted '+k+' differs')
 if accepted.get('runtime_versions')!=EXPECTED:raise ValueError('RealVLG accepted runtime differs')
 if integ.get('revision')!=REVISION:raise ValueError('RealVLG checkpoint revision differs')
 for n,d in integ.get('sha256',{}).items():
  if not (CHECKPOINT/n).is_file() or sha256(CHECKPOINT/n)!=d:raise ValueError('RealVLG checkpoint hash mismatch: '+n)
 train_path=split_path(DATA/'ref_data_shuffled',DATASET,'train'); test_path=split_path(DATA/'ref_data_shuffled',DATASET,'test')
 for sp,p in [('train',train_path),('test',test_path)]:
  if accepted['annotations'][f'{DATASET}/{sp}']!=sha256(p):raise ValueError('Annotation hash differs: '+sp)
 train=torch.load(train_path,map_location='cpu',weights_only=False); test=torch.load(test_path,map_location='cpu',weights_only=False)
 if len(test)!=REQUESTS:raise ValueError('Unexpected test size')
 names={str(r[0]) for r in test}; warm=[(i,r) for i,r in enumerate(train) if str(r[0]) not in names][:WARMUPS]
 hist=read_jsonl(HISTORY/DATASET/'test_predictions.jsonl')
 if len(hist)!=REQUESTS:raise ValueError('Incomplete accepted RGB test')
 for i,(r,row) in enumerate(zip(test,hist)):
  if row.get('index')!=i or row.get('filename')!=str(r[0]) or row.get('caption')!=str(r[3]) or row.get('gt_xyxy')!=gt_box(r):raise ValueError(f'History identity differs {i}')
  if row.get('prompt')!=PROMPT.format(expression=str(r[3])):raise ValueError(f'History prompt differs {i}')
  pred,err=parse_box(row['response']); score=box_iou_float32(pred,gt_box(r)) if pred else 0.
  if row.get('pred_xyxy')!=pred or row.get('parse_error')!=err or abs(float(row['iou'])-score)>1e-6:raise ValueError(f'History parser differs {i}')
 return accepted,env(),train_path,test_path,warm,list(enumerate(test)),hist
class Runtime:
 def __init__(self,device):
  from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
  from qwen_vl_utils import process_vision_info
  self.device=torch.device(device);torch.cuda.set_device(self.device);torch.set_num_threads(4);self.process_vision_info=process_vision_info
  self.processor=AutoProcessor.from_pretrained(str(CHECKPOINT),local_files_only=True,padding_side='left')
  self.model,self.loading=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(CHECKPOINT),torch_dtype=torch.bfloat16,device_map={'':str(self.device)},local_files_only=True,output_loading_info=True,attn_implementation='flash_attention_2')
  if any(self.loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise RuntimeError('RealVLG strict loading failed')
  self.model.eval().requires_grad_(False);self.request_count=0
 @torch.inference_mode()
 def request(self,record,index,timed=False,profile=False):
  image_file=image_path(DATA/'image_data',str(record[0]),'RGB',ROOT); image=Image.open(image_file).convert('RGB');w,h=image.size; phrase=str(record[3]); task=PROMPT.format(expression=phrase)
  messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':task}]}]; chat=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True); imgs,vids=self.process_vision_info(messages)
  inputs=self.processor(text=[chat],images=imgs,videos=vids,padding=True,padding_side='left',return_tensors='pt').to(self.device); started=time.perf_counter_ns() if timed else None; torch.cuda.synchronize(self.device)
  def infer():
   out=self.model.generate(**inputs,use_cache=True,do_sample=False,max_new_tokens=512,pad_token_id=self.processor.tokenizer.eos_token_id); gen=out[:,inputs.input_ids.shape[1]:]; resp=self.processor.batch_decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0];pred,err=parse_box(resp);return gen,resp,pred,err
  if profile:
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True,record_shapes=False,profile_memory=False) as trace:gen,resp,pred,err=infer();torch.cuda.synchronize(self.device)
   computed=profile_ops(trace)
  else:gen,resp,pred,err=infer();torch.cuda.synchronize(self.device);computed={}
  elapsed=(time.perf_counter_ns()-started)/1e9 if timed else None;gt=gt_box(record);iou=float(box_iou_float32(pred,gt)) if pred else 0.; self.request_count+=1
  row=dict(index=index,split='test',filename=str(record[0]),caption=phrase,gt_xyxy=gt,width=w,height=h,prompt=task,actual_chat_prompt=chat,response=resp,response_token_ids=gen[0].cpu().tolist(),output_tokens=int(gen.shape[1]),pred_xyxy=pred,parse_error=err,iou=iou,input_width=int(inputs['image_grid_thw'][0,2])*self.processor.image_processor.patch_size,input_height=int(inputs['image_grid_thw'][0,1])*self.processor.image_processor.patch_size,**computed)
  if timed:row['request_seconds']=elapsed
  return row
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--smoke-only',action='store_true');a=p.parse_args();accepted,environment,train_path,test_path,warm,test,hist=load_plan();print(f'Preflight: RealVLG-R1 3B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; official FA2/pixel tuple/greedy512; fixed GMAC sample=test index0',flush=True)
 if a.check_only:return
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU')
 out=a.output.resolve();allowed=(ROOT/'runs/efficiency_rgb/realvlgr1').resolve()
 if out==allowed or not out.is_relative_to(allowed):raise ValueError('Output must be fresh under '+str(allowed))
 out.mkdir(parents=True,exist_ok=False);sources=[Path(__file__),ROOT/'scripts/realvlgr1_rgb_efficiency_bootstrap.py',ROOT/'scripts/custom_tasks/realvlgr1_rgb_efficiency_zenith.sh',ROOT/'scripts/custom_tasks/common.sh',ROOT/'scripts/realvlgr1_rgbt_dependencies.py',ROOT/'scripts/realvlgr1_rgbt_runtime.py',ROOT/'scripts/rgb_efficiency_support.py',ROOT/'scripts/rgb_efficiency_single_sample.py']
 atomic_json(out/'protocol.json',dict(method='RealVLG-R1-GSPO-Bbox-3B original RGB REC',modality='RGB',run_mode='smoke_only' if a.smoke_only else 'formal',accepted_rgb_root=str(HISTORY),accepted_rgb_protocol_sha256=sha256(ACCEPTED),environment=environment,source_sha256={str(x.relative_to(ROOT)):sha256(x) for x in sources},checkpoint_integrity=accepted['checkpoint_integrity'],prompt=accepted['prompt'],preprocessing=accepted['preprocessing'],precision=accepted['precision'],attention=accepted['attention'],generation=accepted['generation'],parsing=accepted['output'],execution='one native RealVLG model load; 20 image-disjoint FLIR/train warmups; full FLIR/test timed; same instance fixed test index0 GMAC profile',warmup_count=WARMUPS,test_count=REQUESTS,gmac_policy='one fixed test index0; 1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',annotations={'train':sha256(train_path),'test':sha256(test_path)}))
 selected=test[:2] if a.smoke_only else test;sampler=NvmlSampler();closed=False;runtime=None;stage='startup'
 try:
  sampler.start();runtime=Runtime('cuda:0');torch.cuda.synchronize(0);params=sum(x.numel() for x in runtime.model.parameters());info=dict(pid=os.getpid(),model_instance_id=id(runtime.model),model_load_count=1,model_request_count=0,loading_info=runtime.loading,parameter_count=params,parameter_count_b=params/1e9,gpu=torch.cuda.get_device_name(0),gpu_uuid=sampler.uuid);atomic_json(out/'runtime.json',info)
  stage='warmup';sampler.set_phase(stage)
  with (out/'warmup.jsonl').open('x') as f:
   for done,(i,r) in enumerate(warm,1):runtime.request(r,i);f.write(json.dumps({'index':i,'filename':str(r[0]),'phase':'warmup'})+'\n');f.flush()
  torch.cuda.synchronize(0);stage='measure';sampler.set_phase(stage);measured=[];started=time.perf_counter()
  with (out/'measure_requests.jsonl').open('x') as f:
   for done,(i,r) in enumerate(selected,1):
    row=runtime.request(r,i,timed=True)
    measured.append(row)
    f.write(json.dumps(row,ensure_ascii=False)+'\n')
    f.flush()
    if done%20==0 or done==len(selected):
     print(f'rgbtvg_flir/test {done}/{len(selected)} Acc50={100*sum(x["iou"]>=.5 for x in measured)/len(measured):.2f} Acc70={100*sum(x["iou"]>=.7 for x in measured)/len(measured):.2f} invalid={sum(x["pred_xyxy"] is None for x in measured)} elapsed={time.perf_counter()-started:.1f}s',flush=True)
  sampler.set_phase('measure_finished');sampler.stop();nv= sampler.summary();
  with (out/'measure_nvml_samples.jsonl').open('x') as f:f.writelines(json.dumps(x)+'\n' for x in sampler.samples)
  sampler.close();closed=True;info['model_request_count']=runtime.request_count;summary=timing_summary(measured);summary.update(**info,complete_formal_result=(not a.smoke_only and len(measured)==REQUESTS),pytorch_peak_memory={'allocated_bytes':torch.cuda.max_memory_allocated(0),'reserved_bytes':torch.cuda.max_memory_reserved(0)},nvml=nv);atomic_json(out/'measure_summary.json',summary)
  stage='profile';validate_profile_sample({'index':0,'split':'test','filename':str(test[0][1][0]),'caption':str(test[0][1][3])});sampler=NvmlSampler();sampler.start();sampler.set_phase('profile');prof=runtime.request(test[0][1],0,profile=True);sampler.stop();pnv=sampler.summary();sampler.close();closed=True;prof.update(**info,model_reused=True,model_reloaded=False,extra_warmup=False,fixed_sample=PROFILE_SAMPLE,nvml=pnv,prediction_equal={k:prof.get(k)==measured[0].get(k) for k in ('response','pred_xyxy','prompt')});ps=single_sample_summary([prof]);ps.update(prof);atomic_json(out/'profile_summary.json',ps)
  if a.smoke_only:
   checks=[row.get('response')==hist[row['index']].get('response') and row.get('pred_xyxy')==hist[row['index']].get('pred_xyxy') for row in measured]
   if not all(checks) or not ps['successfully_traced'] or not all(prof['prediction_equal'].values()):raise RuntimeError('RealVLG smoke mismatch/profile failure')
   atomic_json(out/'smoke_summary.json',dict(passed=True,diagnostic_only=True,timed_requests=len(measured),warmup_requests=len(warm),model_load_count=1,same_model_instance=True,matches_accepted_rgb=checks,gmacs=prof.get('gmacs')));print('RealVLG GPU smoke passed: 20 warmups, 2 test requests, accepted RGB outputs match, same-model fixed-sample profile',flush=True)
 except BaseException as e:atomic_json(out/f'{stage}_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),complete_formal_result=False));raise
 finally:
  if not closed:
   try:sampler.stop()
   finally:sampler.close()
if __name__=='__main__':main()
