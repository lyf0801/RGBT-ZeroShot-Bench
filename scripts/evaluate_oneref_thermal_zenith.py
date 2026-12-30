#!/usr/bin/env python3
"""OneRef-L official REC inference on RGB-T GroundingBench thermal images."""
import argparse, hashlib, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image
import torchvision.transforms.functional as TF

ROOT=Path(__file__).resolve().parents[1]; OREF=ROOT/'vendor/OneRef'
# Load the project's ``datasets`` package first.  OneRef also ships a
# top-level package with that name, so putting its root first would silently
# select the wrong split loader.
sys.path[:0]=[str(ROOT)]
DATA=ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'; IMAGE_ROOT=DATA/'image_data'
from oneref_thermal_pixels_zenith import resolve_image,thermal_image
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad'); SPLITS=('train','val','test','testA','testB','testC')
from datasets.rgbt_grounding import split_path
from rexseek_resume import append_row, atomic_json, read_rows, validate_prefix
from verify_mllm_zero_shot import box_iou_float32

WEIGHT=ROOT/'checkpoints/oneref/rec_mixup_grounding_pretraining_large_unc_plus_g.pth'; SPM=ROOT/'checkpoints/oneref/beit3.spm'
MEAN=(.485,.456,.406); STD=(.229,.224,.225)
def gt(r): x,y,w,h=map(float,r[2]); return [x,y,x+w,y+h]
def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def summarize(rows):
 n=len(rows); c50=sum(r['iou']>=.5 for r in rows); c70=sum(r['iou']>=.7 for r in rows)
 return {'n':n,'correct50':c50,'correct70':c70,'acc50':c50/max(n,1),'acc70':c70/max(n,1),'invalid':sum(r['pred_xyxy'] is None for r in rows)}
def ns(a):
 return SimpleNamespace(sentencepiece_model=str(SPM),max_query_len=77,frozen_backbone=False,enable_ref_mlm=False,text_mask_prob=.4,use_contrastive_loss=False,use_mask_loss=False,enable_ref_mim=False,mim_mid_layer=0,codebook_size=8192,label_smoothing=.1,drop_worst_ratio=.2,drop_worst_after=12000,vocab_size=64010)
def preprocess(im, size=384):
 w,h=im.size; scale=size/max(w,h); nw,nh=round(w*scale),round(h*scale); im=im.resize((nw,nh),Image.Resampling.BILINEAR)
 x=TF.normalize(TF.to_tensor(im),MEAN,STD); out=torch.zeros(3,size,size); mask=torch.ones(size,size,dtype=torch.int64); top=round((size-nh)/2-.1); left=round((size-nw)/2-.1); out[:,top:top+nh,left:left+nw]=x; mask[top:top+nh,left:left+nw]=0
 return out.unsqueeze(0),mask.unsqueeze(0)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,default=WEIGHT);p.add_argument('--output',type=Path,required=True);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS));p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--log-interval',type=int,default=20);p.add_argument('--check-only',action='store_true');a=p.parse_args()
 if a.output.resolve().is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
 if a.limit is not None and a.limit<=0:p.error('Limit must be positive')
 if not a.model.is_file(): raise FileNotFoundError(a.model)
 manifest={'modality':'T','evaluator_sha256':sha256(Path(__file__)),'thermal_loader_sha256':sha256(ROOT/'scripts/oneref_thermal_pixels_zenith.py'),'tokenizer_sha256':sha256(SPM),'method':'OneRef-L (official REC mixup UNC+G)','model':str(a.model.resolve()),'model_sha256':sha256(a.model),'input':'official OneRef resize long side 384, center pad to 384x384, ImageNet normalization','prediction':'official OneRef BEiT-3 grounding head, normalized cxcywh converted to xyxy','datasets':a.datasets,'splits':a.splits,'limit':a.limit}
 a.output.mkdir(parents=True,exist_ok=True); mp=a.output/'protocol.json'
 if mp.exists():
  old=json.loads(mp.read_text())
  for k in manifest:
   if old.get(k)!=manifest[k]: raise ValueError(f'Protocol mismatch: {k}')
 else: atomic_json(mp,manifest)
 plans=[]
 for ds in a.datasets:
  for sp in a.splits:
   recs=torch.load(split_path(DATA/'ref_data_shuffled',ds,sp),map_location='cpu',weights_only=False)
   if a.limit is not None: recs=recs[:a.limit]
   for rec in recs:resolve_image(IMAGE_ROOT,rec[0])
   exp=[{'index':i,'filename':str(r[0]),'caption':str(r[3]).replace('\n',' ').strip().lower(),'gt_xyxy':gt(r)} for i,r in enumerate(recs)]
   path=a.output/ds/f'{sp}_predictions.jsonl';tmp=path.with_suffix('.jsonl.tmp');saved=path if path.exists() else tmp; rows=read_rows(saved,repair_tail=saved==tmp);validate_prefix(rows,exp,('index','filename','caption','gt_xyxy'),saved);plans.append((ds,sp,recs,exp,path,tmp,rows))
   for row in rows:
    if row.get('modality')!='T':raise ValueError('Non-thermal cache')
    if abs(box_iou_float32(row['pred_xyxy'],row['gt_xyxy'])-row['iou'])>1e-6:raise ValueError('Cached IoU mismatch')
 print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records',flush=True)
 if a.check_only:return
 if all(len(x[-1])==len(x[2]) for x in plans):
  metrics={}
  for ds,sp,recs,exp,path,tmp,rows in plans:metrics.setdefault(ds,{})[sp]=summarize(rows)
  atomic_json(a.output/'metrics.json',metrics);print('All cached predictions verified; no model initialization',flush=True);return
 # OneRef's official code uses a top-level ``models`` package.  Add its root
 # only after the RGB-T dataset package has been imported and cached.
 sys.path.insert(0, str(OREF))
 import timm
 import models.OneRef_model
 from timm.models import create_model
 model=create_model('beit3_large_patch16_384_grounding',sys_args=ns(a),pretrained=False,drop_path_rate=0.0,vocab_size=64010,checkpoint_activations=None)
 ck=torch.load(a.model,map_location='cpu'); state=ck.get('model',ck); missing,unexpected=model.load_state_dict(state,strict=False); print(f'checkpoint epoch={ck.get("epoch","na")} missing={len(missing)} unexpected={len(unexpected)}',flush=True)
 atomic_json(a.output/'loading_info.json',dict(missing_keys=list(missing),unexpected_keys=list(unexpected)))
 model.to(a.device).eval(); metrics={}
 for ds,sp,recs,exp,path,tmp,rows in plans:
  if len(rows)==len(recs):metrics.setdefault(ds,{})[sp]=summarize(rows);continue
  path.parent.mkdir(parents=True,exist_ok=True); c50=sum(r['iou']>=.5 for r in rows);c70=sum(r['iou']>=.7 for r in rows);invalid=sum(r['pred_xyxy'] is None for r in rows);start=len(rows);t=time.time()
  with tmp.open('a',encoding='utf8') as f:
   for i,rec in enumerate(recs[start:],start):
    thermal,pixel_sha=thermal_image(resolve_image(IMAGE_ROOT,rec[0]));img,imask=preprocess(thermal)
    with torch.inference_mode(): pred,*_=model(img.to(a.device),imask.to(a.device),[str(rec[3]).replace('\n',' ').strip().lower()])
    cx,cy,w,h=[float(x) for x in pred[0].detach().cpu()]; predxy=[(cx-w/2)*384,(cy-h/2)*384,(cx+w/2)*384,(cy+h/2)*384]; predxy=[max(0,min(384,x)) for x in predxy]
    # map padded 384 coordinates back to original image coordinates
    ow,oh=thermal.size
    scale=384/max(ow,oh); nw,nh=round(ow*scale),round(oh*scale); left=round((384-nw)/2-.1);top=round((384-nh)/2-.1); predxy=[(predxy[0]-left)/scale,(predxy[1]-top)/scale,(predxy[2]-left)/scale,(predxy[3]-top)/scale]
    iou=box_iou_float32(predxy,exp[i]['gt_xyxy']); append_row(f,dict(exp[i],modality='T',thermal_pixels_sha256=pixel_sha,width=ow,height=oh,raw_cxcywh=[cx,cy,w,h],pred_xyxy=predxy,score=1.0,iou=iou));c50+=iou>=.5;c70+=iou>=.7
    if (i+1)%a.log_interval==0 or i+1==len(recs):print(f'{ds}/{sp} {i+1}/{len(recs)} Acc50={100*c50/(i+1):.2f} Acc70={100*c70/(i+1):.2f} invalid={invalid} elapsed={time.time()-t:.1f}s',flush=True)
  tmp.replace(path);metrics.setdefault(ds,{})[sp]=summarize(read_rows(path));atomic_json(a.output/'metrics.json',metrics)
 atomic_json(a.output/'metrics.json',metrics);print(f'Completed: {a.output}',flush=True)
if __name__=='__main__':main()
