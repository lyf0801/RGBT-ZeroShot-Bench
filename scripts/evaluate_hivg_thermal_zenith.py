#!/usr/bin/env python3
"""Official HiVG-L mixup grounding checkpoint, thermal-only REC evaluation."""
import argparse, hashlib, json, sys, time, os
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image
import torchvision.transforms.functional as TF

ROOT=Path(__file__).resolve().parents[1]; HVG=ROOT/'vendor/HiVG'; sys.path.insert(0,str(ROOT))
HOME=ROOT.parents[1]; DATA=HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'; IMAGE_ROOT=DATA/'image_data/rgbtvg/rgbtvg-images/all/ir'
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad'); SPLITS=('train','val','test','testA','testB','testC')
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row,atomic_json,read_rows,validate_prefix
from verify_mllm_zero_shot import box_iou_float32
WEIGHT=ROOT/'checkpoints/hivg/extracted/mixup_pretraining_large/mixup/best_checkpoint.pth'; CLIP=ROOT/'checkpoints/clip-vit-large-patch14'; MEAN=(.485,.456,.406); STD=(.229,.224,.225)
def gt(r):x,y,w,h=map(float,r[2]);return [x,y,x+w,y+h]
def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def thermal_path(name):
 p=IMAGE_ROOT/name
 if p.is_file():return p
 if p.is_symlink():
  t=os.readlink(p)
  if t.startswith('../../'):
   q=HOME/t[len('../../'):]
   if q.is_file():return q
 raise FileNotFoundError(p)
def thermal_image(name):
 p=thermal_path(name)
 with Image.open(p) as im:a=np.asarray(im)
 if a.ndim==3:a=a[...,0]
 if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('Expected uint8 thermal channel')
 a=np.ascontiguousarray(np.repeat(a[...,None],3,axis=2))
 return Image.fromarray(a),hashlib.sha256(a.tobytes()).hexdigest()
def summary(rows):
 n=len(rows);a=sum(r['iou']>=.5 for r in rows);b=sum(r['iou']>=.7 for r in rows)
 return {'n':n,'correct50':a,'correct70':b,'acc50':a/max(n,1),'acc70':b/max(n,1),'invalid':sum(r['pred_xyxy'] is None for r in rows)}
def prep(im,size=224):
 w,h=im.size;s=size/max(w,h);nw,nh=round(w*s),round(h*s);im=im.resize((nw,nh),Image.Resampling.BILINEAR);x=TF.normalize(TF.to_tensor(im),MEAN,STD);out=torch.zeros(3,size,size);mask=torch.ones(size,size,dtype=torch.bool);top=round((size-nh)/2-.1);left=round((size-nw)/2-.1);out[:,top:top+nh,left:left+nw]=x;mask[top:top+nh,left:left+nw]=False;return out.unsqueeze(0),mask.unsqueeze(0),s,left,top
def args_for(a):
 return SimpleNamespace(model='ViT-L/14',model_name='HiVG',imsize=224,max_query_len=77,dataset='mixup',mixup_pretrain=True,warmup=False,enable_adaptive_weights=False,hi_lora_stage=0,clip_path=str(CLIP),vl_hidden_dim=768,vl_dropout=0.1,vl_nheads=8,vl_dim_feedforward=2048,vl_enc_layers=6,vl_dec_layers=6,normalize_before=True,enable_ref_mlm=False,use_mask_loss=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,default=WEIGHT);p.add_argument('--output',type=Path,required=True);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS));p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true');a=p.parse_args()
 if not a.model.is_file():raise FileNotFoundError(a.model)
 if a.limit is not None and a.limit<=0:p.error('--limit must be positive')
 if a.output.resolve().is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
 manifest={'modality':'T','evaluator_sha256':sha256(Path(__file__)),'method':'HiVG-L (official mixup grounding pretraining)','model':str(a.model.resolve()),'model_sha256':sha256(a.model),'clip_model':str(CLIP.resolve()),'input':'official HiVG 224x224 long-side resize, center padding, ImageNet normalization','prediction':'official HiVG regression head, normalized cxcywh converted to original-image xyxy','datasets':a.datasets,'splits':a.splits,'limit':a.limit}
 a.output.mkdir(parents=True,exist_ok=True);mp=a.output/'protocol.json'
 if mp.exists():
  old=json.loads(mp.read_text())
  for k in ('modality','evaluator_sha256','method','model_sha256','datasets','splits','limit'):
   if old.get(k)!=manifest[k]:raise ValueError(f'Protocol mismatch: {k}')
 else:atomic_json(mp,manifest)
 plans=[]
 for ds in a.datasets:
  for sp in a.splits:
   recs=torch.load(split_path(DATA/'ref_data_shuffled',ds,sp),map_location='cpu',weights_only=False)
   if a.limit is not None:recs=recs[:a.limit]
   for r in recs:thermal_path(str(r[0]))
   exp=[{'modality':'T','index':i,'filename':str(r[0]),'caption':str(r[3]).replace('\n',' ').strip(),'gt_xyxy':gt(r)} for i,r in enumerate(recs)]
   path=a.output/ds/f'{sp}_predictions.jsonl';tmp=path.with_suffix('.jsonl.tmp');saved=path if path.exists() else tmp;rows=read_rows(saved,repair_tail=saved==tmp);validate_prefix(rows,exp,('modality','index','filename','caption','gt_xyxy'),saved);plans.append((ds,sp,recs,exp,path,tmp,rows))
 print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records',flush=True)
 if a.check_only:return
 if all(len(x[-1])==len(x[2]) for x in plans):
  atomic_json(a.output/'metrics.json',{ds:{sp:summary(rows) for d,sp,rs,ex,pa,tm,rows in plans if d==ds} for ds in a.datasets});print('Completed cached resume; no model loaded',flush=True);return
 sys.path.insert(0,str(HVG));from models import build_model;from utils.misc import NestedTensor
 model=build_model(args_for(a));ck=torch.load(a.model,map_location='cpu');state=ck.get('model',ck);missing,unexpected=model.load_state_dict(state,strict=False);print(f'checkpoint epoch={ck.get("epoch","na")} missing={len(missing)} unexpected={len(unexpected)}',flush=True);allowed={'ml_text_feat_perceiver.weight','ml_text_feat_perceiver.bias'}|{f'clip.base_model.model.vision_model.encoder.layers.{i}.{k}' for i in (4,10,16,22) for k in ('cross_gate.weight','cross_gate.bias','cross_adaptive_weights.0.weight')};assert set(missing)==allowed and unexpected==['clip.base_model.model.text_model.embeddings.position_ids'],(missing,unexpected);atomic_json(a.output/'load_audit.json',dict(missing=missing,unexpected=unexpected,reason='adaptive weights disabled; ml_text_feat_perceiver never called; position_ids generated buffer'));model.to(a.device).eval();metrics={}
 def forbid_unused(module,inputs):raise RuntimeError('Unloaded branch unexpectedly used')
 for name,module in model.named_modules():
  if name=='ml_text_feat_perceiver' or name.endswith('cross_gate') or 'cross_adaptive_weights.' in name:module.register_forward_pre_hook(forbid_unused)
 for ds,sp,recs,exp,path,tmp,rows in plans:
  if len(rows)==len(recs):metrics.setdefault(ds,{})[sp]=summary(rows);continue
  path.parent.mkdir(parents=True,exist_ok=True);c50=sum(r['iou']>=.5 for r in rows);c70=sum(r['iou']>=.7 for r in rows);invalid=sum(r['pred_xyxy'] is None for r in rows);start=len(rows);t=time.time()
  with tmp.open('a',encoding='utf8') as f:
   for i,rec in enumerate(recs[start:],start):
    original,pixel_sha=thermal_image(rec[0]);ow,oh=original.size;im,mask,s,left,top=prep(original)
    with torch.inference_mode():pred,*_=model(NestedTensor(im.to(a.device),mask.to(a.device)),[str(rec[3]).replace('\n',' ').strip()])
    cx,cy,w,h=[float(x) for x in pred[0].detach().cpu()];q=[(cx-w/2)*224,(cy-h/2)*224,(cx+w/2)*224,(cy+h/2)*224];predxy=[(q[0]-left)/s,(q[1]-top)/s,(q[2]-left)/s,(q[3]-top)/s];predxy=[max(0,min(ow,predxy[0])),max(0,min(oh,predxy[1])),max(0,min(ow,predxy[2])),max(0,min(oh,predxy[3]))];iou=box_iou_float32(predxy,exp[i]['gt_xyxy']);append_row(f,dict(exp[i],pred_xyxy=predxy,raw_cxcywh=[cx,cy,w,h],width=ow,height=oh,scale=s,left=left,top=top,thermal_pixels_sha256=pixel_sha,score=1.0,iou=iou));c50+=iou>=.5;c70+=iou>=.7
    if (i+1)%a.log_interval==0 or i+1==len(recs):print(f'{ds}/{sp} {i+1}/{len(recs)} Acc50={100*c50/(i+1):.2f} Acc70={100*c70/(i+1):.2f} invalid={invalid} elapsed={time.time()-t:.1f}s',flush=True)
  tmp.replace(path);metrics.setdefault(ds,{})[sp]=summary(read_rows(path));atomic_json(a.output/'metrics.json',metrics)
 atomic_json(a.output/'metrics.json',metrics);print(f'Completed: {a.output}',flush=True)
if __name__=='__main__':main()
