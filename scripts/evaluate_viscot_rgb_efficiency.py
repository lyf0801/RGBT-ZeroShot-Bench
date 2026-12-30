#!/usr/bin/env python3
"""Measure VisCoT-13B RGB efficiency on FLIR/test."""
import argparse, hashlib, importlib.metadata, json, os, re, sys, time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'vendor/Visual-CoT'),str(ROOT/'scripts')]
import torch
from PIL import Image
from datasets.rgbt_grounding import split_path
from rgb_efficiency_single_sample import PROFILE_SAMPLE,single_sample_summary,validate_profile_sample
from rgb_efficiency_support import NvmlSampler,atomic_json,timing_summary
from verify_mllm_zero_shot import box_iou_float32
DATA=ROOT.parent/'dataset_and_pretrain_model/datasets/VG'; MODEL=ROOT/'checkpoints/viscot-13b-336'; CLIP=ROOT/'checkpoints/clip-vit-large-patch14-336'; DATASET='rgbtvg_flir'; REQUESTS=2104; WARMUPS=20
REPO='deepcs233/VisCoT-13b-336';REVISION='39c0f3679494b99e606acec26eec82b089a504b0';SOURCE='83212ae474ab46b70048a6df6a386cff6589ff92'; MAC_OPERATORS={'aten::mm','aten::bmm','aten::addmm','aten::conv2d'}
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
def parse(text,w,h):
 m=re.search(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',text)
 if not m:return None
 v=list(map(float,m.groups()));side=max(w,h);x1,y1,x2,y2=[z*side for z in v]
 if w>h:y1-=(w-h)//2;y2-=(w-h)//2
 elif h>w:x1-=(h-w)//2;x2-=(h-w)//2
 b=[max(0.,min(float(w),x1)),max(0.,min(float(h),y1)),max(0.,min(float(w),x2)),max(0.,min(float(h),y2))]
 return b if b[2]>b[0] and b[3]>b[1] else None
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
 def __init__(self,device):
  from llava.model.builder import load_pretrained_model
  from llava.utils import disable_torch_init
  from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
  from transformers import CLIPImageProcessor,CLIPVisionModel
  self.device=device
  def local_clip(obj,device_map=None):
   obj.image_processor=CLIPImageProcessor.from_pretrained(str(CLIP));obj.vision_tower=CLIPVisionModel.from_pretrained(str(CLIP));obj.vision_tower.requires_grad_(False);obj.is_loaded=True
  CLIPVisionTower.load_model=local_clip;disable_torch_init()
  self.tokenizer,self.model,self.image_processor,_=load_pretrained_model(str(MODEL),None,'llava-viscot-13b-336',device_map='auto');self.model.eval();self.device=next(self.model.parameters()).device;self.count=0
  from llava.mm_utils import tokenizer_image_token,process_images
  from llava.constants import IMAGE_TOKEN_INDEX,DEFAULT_IMAGE_TOKEN
  from llava.conversation import conv_templates,SeparatorStyle
  self.tokenizer_image_token=tokenizer_image_token;self.process_images=process_images;self.IMAGE_TOKEN_INDEX=IMAGE_TOKEN_INDEX;self.DEFAULT_IMAGE_TOKEN=DEFAULT_IMAGE_TOKEN;self.conv_templates=conv_templates;self.SeparatorStyle=SeparatorStyle
 def request(self,r,index,timed=False,profile=False):
  p=image_path(r[0]);
  with Image.open(p) as im:w,h=im.size;image=im.convert('RGB')
  phrase=str(r[3]).strip().lower();prompt=f'Locate the region this sentence describes: {phrase}. Please provide the bounding box coordinates.';conv=self.conv_templates['vicuna_v1'].copy();conv.append_message(conv.roles[0],self.DEFAULT_IMAGE_TOKEN+'\n'+prompt);conv.append_message(conv.roles[1],None);ids=self.tokenizer_image_token(conv.get_prompt(),self.tokenizer,self.IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(self.device);tensor=self.process_images([image],self.image_processor,self.model.config)[0].unsqueeze(0).to(device=self.device,dtype=torch.bfloat16)
  def infer():
   out=self.model.generate(ids,images=tensor,do_sample=False,temperature=0,num_beams=1,max_new_tokens=128,use_cache=True);text=self.tokenizer.batch_decode(out[:,ids.shape[1]:],skip_special_tokens=True)[0].strip();stop=conv.sep if conv.sep_style!=self.SeparatorStyle.TWO else conv.sep2
   if stop and text.endswith(stop):text=text[:-len(stop)].strip()
   return out,text,parse(text,w,h)
  start=time.perf_counter_ns() if timed else None
  if profile:
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True,record_shapes=False,profile_memory=False) as tr:out,text,pred=infer();torch.cuda.synchronize()
   comp=profops(tr)
  else:out,text,pred=infer();torch.cuda.synchronize();comp={}
  self.count+=1;g=gt(r);row=dict(index=index,split='test',filename=str(r[0]),caption=str(r[3]),input_phrase=str(r[3]),prompt=prompt,response=text,response_token_ids=out[0].cpu().tolist(),width=w,height=h,pred_xyxy=pred,gt_xyxy=g,iou=float(box_iou_float32(pred,g)) if pred else 0.,**comp)
  if timed:row['request_seconds']=(time.perf_counter_ns()-start)/1e9
  return row
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--smoke-only',action='store_true');a=p.parse_args();trp,tep,warm,test=plan();print(f'Preflight: VisCoT-13B RGB FLIR/test={REQUESTS}; image-disjoint train warmup={WARMUPS}; official LLaVA336 square-pad/lowercase/greedy128/BF16; fixed GMAC sample=test index0',flush=True)
 if a.check_only:return
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
 out=a.output.resolve();allowed=(ROOT/'runs/efficiency_rgb/viscot').resolve()
 if out==allowed or not out.is_relative_to(allowed):raise ValueError('Output must be a fresh child under '+str(allowed))
 out.mkdir(parents=True,exist_ok=False);atomic_json(out/'protocol.json',dict(method='VisCoT-13B official RGB efficiency',modality='RGB',repo=REPO,revision=REVISION,prompt='Locate the region this sentence describes: {expression}. Please provide the bounding box coordinates.',preprocessing='official LLaVA 336 square-pad RGB; expression strip/lowercase',generation={'do_sample':False,'temperature':0,'num_beams':1,'max_new_tokens':128,'use_cache':True},parsing='first normalized [x1,y1,x2,y2] tuple; undo square padding',execution='one native model; 20 disjoint train warmups; full FLIR/test; fixed test index0 GMAC',warmup_count=WARMUPS,test_count=REQUESTS,gmac_policy='1 GMAC=1e9 MAC; 1 MAC=2 FLOPs',annotations={'train':sha(trp),'test':sha(tep)},checkpoint_sha256=sha(MODEL/'integrity_verified.json'),clip_sha256=sha(CLIP/'pytorch_model.bin'),environment={n:package_version(n) for n in ('torch','transformers')}))
 selected=test[:2] if a.smoke_only else test;sampler=NvmlSampler();closed=False
 try:
  sampler.start();rt=Runtime('cuda:0');params=sum(x.numel() for x in rt.model.parameters());info=dict(model_load_count=1,model_request_count=0,parameter_count=params,parameter_count_b=params/1e9,gpu=torch.cuda.get_device_name(0),gpu_uuid=sampler.uuid);atomic_json(out/'runtime.json',info);sampler.set_phase('warmup')
  with (out/'warmup.jsonl').open('x') as f:
   for i,r in warm:rt.request(r,i);f.write(json.dumps({'index':i,'filename':str(r[0]),'phase':'warmup'})+'\n')
  sampler.set_phase('measure');rows=[];start=time.perf_counter()
  with (out/'measure_requests.jsonl').open('x') as f:
   for done,(i,r) in enumerate(selected,1):
    row=rt.request(r,i,timed=True);rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
    if done%20==0 or done==len(selected):print(f'FLIR/test {done}/{len(selected)} Acc50={100*sum(x["iou"]>=.5 for x in rows)/done:.2f} Acc70={100*sum(x["iou"]>=.7 for x in rows)/done:.2f} invalid={sum(x["pred_xyxy"] is None for x in rows)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
  sampler.stop();nv=sampler.summary();sampler.close();closed=True;info['model_request_count']=rt.count;s=timing_summary(rows);s.update(info,complete_formal_result=(not a.smoke_only and len(rows)==REQUESTS),pytorch_peak_memory={'allocated_bytes':torch.cuda.max_memory_allocated(0),'reserved_bytes':torch.cuda.max_memory_reserved(0)},nvml=nv);atomic_json(out/'measure_summary.json',s)
  sampler=NvmlSampler();sampler.start();sampler.set_phase('profile');validate_profile_sample({'index':0,'split':'test','filename':str(test[0][1][0]),'caption':str(test[0][1][3])});pr=rt.request(test[0][1],0,profile=True);sampler.stop();pnv=sampler.summary();sampler.close();closed=True;pr.update(info,model_reused=True,model_reloaded=False,extra_warmup=False,fixed_sample=PROFILE_SAMPLE,nvml=pnv,prediction_equal={k:pr.get(k)==rows[0].get(k) for k in ('response','pred_xyxy','prompt')});ps=single_sample_summary([pr]);ps.update(pr);atomic_json(out/'profile_summary.json',ps)
  if a.smoke_only:
   if not all(pr['prediction_equal'].values()) or not ps['successfully_traced']:raise RuntimeError('VisCoT smoke mismatch/profile failure')
   atomic_json(out/'smoke_summary.json',dict(passed=True,diagnostic_only=True,timed_requests=len(rows),warmup_requests=len(warm),model_load_count=1,same_model_instance=True,gmacs=pr.get('gmacs')));print('VisCoT GPU smoke passed',flush=True)
 finally:
  if not closed:
   try:sampler.stop()
   finally:sampler.close()
if __name__=='__main__':main()
