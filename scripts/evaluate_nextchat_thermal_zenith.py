#!/usr/bin/env python3
"""Official NExT-Chat 7B-336 thermal-only referring-expression evaluation."""
import argparse,fcntl,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT))
import torch
from datasets.rgbt_grounding import split_path
from nextchat_thermal_runtime_zenith import NextChatRuntime,REPO_COMMIT,WEIGHT_REVISION,CLIP_REVISION,resolve_image
from rexseek_resume import append_row,atomic_json,read_rows
from verify_mllm_zero_shot import box_iou_float32
DATA=ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG'
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad');SPLITS=('train','val','test','testA','testB','testC')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def gtbox(rec):
 x,y,w,h=map(int,rec[2]);return [x,y,x+w,y+h]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',type=Path,default=ROOT/'checkpoints/nextchat-7b-336')
 p.add_argument('--clip',type=Path,default=ROOT/'checkpoints/clip-vit-large-patch14-336')
 p.add_argument('--sam',type=Path,default=ROOT/'checkpoints/sam/sam_vit_h_4b8939.pth')
 p.add_argument('--data-root',type=Path,default=DATA/'image_data')
 p.add_argument('--split-root',type=Path,default=DATA/'ref_data_shuffled')
 p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS))
 p.add_argument('--device',default='cuda:0');p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true')
 a=p.parse_args()
 if a.limit is not None and a.limit<=0:p.error('--limit must be positive')
 actual=subprocess.check_output(['git','-C',str(ROOT/'vendor/NextChat'),'rev-parse','HEAD'],text=True).strip()
 if actual!=REPO_COMMIT:raise ValueError(f'Unexpected official NExT-Chat commit {actual}')
 plans=[]; annotations={}
 for ds in a.datasets:
  for sp in a.splits:
   ann=split_path(a.split_root,ds,sp);records=torch.load(ann,map_location='cpu',weights_only=False);total=len(records)
   if a.limit:records=records[:a.limit]
   for rec in records:
    image=resolve_image(a.data_root,rec[0])
    if not image.is_file():raise FileNotFoundError(image)
    if not str(rec[3]).strip():raise ValueError(f'Empty expression in {ann}')
   annotations[f'{ds}/{sp}']=sha(ann);plans.append((ds,sp,records,total))
 print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records',flush=True)
 if a.check_only:return
 for path in (a.model/'config.json',a.model/'pytorch_model.bin.index.json',a.model/'integrity_verified.json',a.clip/'preprocessor_config.json',a.clip/'integrity_verified.json',a.sam):
  if not path.is_file():raise FileNotFoundError(path)
 for directory,revision in ((a.model,WEIGHT_REVISION),(a.clip,CLIP_REVISION)):
  integrity=json.loads((directory/'integrity_verified.json').read_text())
  if integrity['revision']!=revision:raise ValueError('Weight revision mismatch')
  for name,digest in integrity['sha256'].items():
   if sha(directory/name)!=digest:raise ValueError('Weight SHA mismatch: '+name)
 a.output=a.output.resolve()
 if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):p.error('RGB output protected')
 if a.output.exists() and any(a.output.iterdir()) and not a.resume:raise FileExistsError(f'Output exists: {a.output}; use --resume')
 a.output.mkdir(parents=True,exist_ok=True);lock=(a.output/'.evaluation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 manifest=dict(evaluator_sha256=sha(Path(__file__)),rgb_runtime_sha256=sha(ROOT/'scripts/nextchat_runtime.py'),thermal_runtime_sha256=sha(ROOT/'scripts/nextchat_thermal_runtime_zenith.py'),model='AoZhang/nextchat-7b-336',weight_revision=WEIGHT_REVISION,clip='openai/clip-vit-large-patch14-336',clip_revision=CLIP_REVISION,
  official_source_commit=REPO_COMMIT,input_modality='T only; original uint8 thermal first channel repeated3 lossless PNG',input_size='official 336x336; Expand2square + official CLIP processor',precision='official BF16',
  prompt='official REC template: Where is {expression} in the image?',decoder='official generate_rec coordinate-regression head (one box); official de_transform_box inverse square padding',
  sam_checkpoint='checkpoints/sam/sam_vit_h_4b8939.pth' if a.sam == ROOT/'checkpoints/sam/sam_vit_h_4b8939.pth' else str(a.sam),sam_role='required by official NextChatForSegLM initialization; segmentation output is not used',annotations=annotations,limit=a.limit,iou='float32 continuous xyxy; >=0.5 and >=0.7',invalid_policy='count as miss; no retry')
 protocol=a.output/'protocol.json'
 if protocol.exists():
  old=json.loads(protocol.read_text())
  for k,v in manifest.items():
   if old.get(k)!=v:raise ValueError(f'Protocol mismatch: {k}; use separate output')
 else:atomic_json(protocol,manifest)
 metrics_path=a.output/'metrics.json';metrics=json.loads(metrics_path.read_text()) if metrics_path.exists() else {};runtime=None
 for ds,sp,records,total in plans:
  predpath=a.output/ds/f'{sp}_predictions.jsonl';predpath.parent.mkdir(parents=True,exist_ok=True);rows=read_rows(predpath,repair_tail=True)
  n=c50=c70=invalid=0; isum=0.
  if len(rows)>len(records):raise ValueError(f'Too many cached rows {predpath}')
  for i,row in enumerate(rows):
   rec=records[i];gt=gtbox(rec)
   if row.get('modality')!='T':raise ValueError('Non-thermal cache')
   if (row['index'],row['filename'],row['caption'],row['gt_xyxy'])!=(i,rec[0],str(rec[3]),gt):raise ValueError(f'Resume sample mismatch {predpath}:{i}')
   iou=box_iou_float32(row['pred_xyxy'],gt) if row['pred_xyxy'] else 0.
   if abs(iou-row['iou'])>1e-5:raise ValueError(f'Resume IoU mismatch {predpath}:{i}')
   n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=row['pred_xyxy'] is None;isum+=iou
  if n<len(records) and runtime is None:runtime=NextChatRuntime(a.model,a.clip,a.sam)
  started=time.perf_counter();print(f'{ds}/{sp}: resuming {n}/{len(records)}',flush=True)
  with predpath.open('a',encoding='utf-8') as f:
   for i in range(n,len(records)):
    rec=records[i];image=resolve_image(a.data_root,rec[0]);result=runtime(image,str(rec[3]));gt=gtbox(rec);box=result['pred_xyxy'];iou=box_iou_float32(box,gt) if box else 0.
    append_row(f,dict(index=i,filename=rec[0],caption=str(rec[3]),modality='T',thermal_pixels_sha256=result['thermal_pixels_sha256'],width=result['width'],height=result['height'],pred_xyxy=box,raw_normalized_xyxy=result['raw_normalized_xyxy'],gt_xyxy=gt,iou=iou))
    n+=1;c50+=iou>=.5;c70+=iou>=.7;invalid+=box is None;isum+=iou
    if n%20==0 or n==len(records):print(f'{ds}/{sp} {n}/{len(records)} Acc50={100*c50/n:.2f} Acc70={100*c70/n:.2f} invalid={invalid} elapsed={time.perf_counter()-started:.1f}s',flush=True)
  metrics.setdefault(ds,{})[sp]=dict(n=n,full_split_n=total,complete=n==total,correct50=c50,correct70=c70,invalid=invalid,acc50=c50/max(n,1),acc70=c70/max(n,1),mean_iou=isum/max(n,1),prediction_file=str(predpath),annotation_sha256=annotations[f'{ds}/{sp}']);atomic_json(metrics_path,metrics)
 print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
