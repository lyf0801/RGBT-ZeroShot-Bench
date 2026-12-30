"""RexSeek official GDINO demo functions; full expression supplied to both CLI text fields."""
import argparse,ast,hashlib,json,os,random,sys,time,importlib.metadata,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];HOME=ROOT.parents[1]
sys.path[:0]=[str(ROOT/'vendor/GroundingDINO'),str(ROOT/'vendor/RexSeek'),str(ROOT),str(ROOT/'scripts')]
import torch,numpy as np
from PIL import Image
from datasets.rgbt_grounding import split_path
from rexseek_resume import read_rows,append_row,atomic_json
from score_selected_region import select_region
from evaluate_rexseek import verify_loaded_weights
from verify_mllm_zero_shot import box_iou_float32
from rexseek.builder import load_rexseek_model
from rexseek.model.architecture.rexseek import RexSeekQwenConfig
from rexseek.utils.inference_utils import prepare_input_for_rexseek,modify_processor_resolution
from rexseek.tools.visualize import convert_all_cate_prediction_to_ans
from groundingdino.models import build_model
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.misc import clean_state_dict
from groundingdino.util.inference import predict
import groundingdino.datasets.transforms as T
from typing import Any,Union
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def file_sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def official_functions():
 src=ROOT/'vendor/RexSeek/demos/rexseek_grounding_dino.py';tree=ast.parse(src.read_text())
 nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('gdino_load_image','inference_gdino','inference_rexseek')]
 ns=dict(torch=torch,T=T,np=np,Image=Image,Any=Any,Union=Union,predict=predict,prepare_input_for_rexseek=prepare_input_for_rexseek)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),ns);return ns

from realvlgr1_thermal_pixels import resolve_image, thermal_image
def image_path(name):
 return resolve_image(HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data', name)
def gt(r):
 x,y,w,h=map(int,r[2]);return [x,y,x+w,y+h]
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'runs/custom_official_t/rexseek/full');p.add_argument('--limit',type=int);p.add_argument('--splits',nargs='+',default=['train','val','test','testA','testB','testC'],choices=['train','val','test','testA','testB','testC']);p.add_argument('--datasets',nargs='+',default=['rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad'],choices=['rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad']);p.add_argument('--check-only',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
 if a.limit is not None and a.limit<=0:p.error('limit must be positive')
 a.output=a.output.resolve()
 if a.output.is_relative_to((ROOT/'runs/custom_official_rgb').resolve()):raise ValueError('RGB output protected')
 a.output.parent.mkdir(parents=True,exist_ok=True)
 lock=(a.output.parent/(a.output.name+'.evaluation.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plans=[];annotations={}
 for ds in a.datasets:
  for sp in a.splits:
   ann=split_path(HOME/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled',ds,sp);rr=torch.load(ann,map_location='cpu',weights_only=False);total=len(rr);rr=rr[:a.limit] if a.limit else rr;annotations[ds+'/'+sp]=file_sha(ann)
   for r in rr:
    image_path(r[0])
    if not str(r[3]).strip():raise ValueError('Empty expression')
   plans.append((ds,sp,rr,total))
 print(f'Preflight passed: {len(plans)} splits, {sum(len(x[2]) for x in plans)} records',flush=True)
 if a.check_only:return
 ck=ROOT/'checkpoints/rexseek-3b';dc=ROOT/'checkpoints/groundingdino-original-swint';cfgpath=ROOT/'vendor/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py'
 protocol=dict(method='Original GroundingDINO Swin-T OGC + RexSeek-3B',protocol_version='official_ogc_thermal_v1',rgb_only=False,modality='T',input='original uint8 thermal first channel repeated3, original size PIL shared by detector and RexSeek; unchanged official processors',
  adaptation='same full expression provided as official --objects (single item) and --referring; no GT categories; first literal object index in complete objects regions, invalid first selection is a miss',
  detector='original IDEA SwinT OGC',thresholds=dict(box=.25,text=.25),candidate_order='native output; no score sort, NMS or top100 truncation',
  weights={name:json.loads((path/'integrity_verified.json').read_text()) for name,path in [('rexseek',ck),('gdino',dc)]},
  sources={str(q.relative_to(ROOT)):file_sha(q) for q in [Path(__file__),ROOT/'scripts/realvlgr1_thermal_pixels.py',ROOT/'scripts/evaluate_rexseek_official_zenith.py',cfgpath,ROOT/'vendor/RexSeek/demos/rexseek_grounding_dino.py',ROOT/'scripts/rexseek_protocol.py',ROOT/'vendor/RexSeek/rexseek/tools/visualize.py',ROOT/'vendor/RexSeek/rexseek/utils/inference_utils.py']},annotations=annotations,limit=a.limit,
  precision='official RexSeek FP16 weights and BF16 autocast, original GDINO FP32',datasets=a.datasets,splits=a.splits,seed=2026)
 if a.output.exists() and any(a.output.iterdir()) and not a.resume:raise ValueError('Output exists; use --resume')
 a.output.mkdir(parents=True,exist_ok=True);pp=a.output/'protocol.json'
 if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError('Incompatible protocol; refusing old candidates')
 if any(a.output.iterdir()) and not pp.exists():raise ValueError('Output contains unversioned legacy files')
 atomic_json(pp,protocol);metrics={};pending=[]
 for ds,sp,rr,total in plans:
  out=a.output/ds/f'{sp}_predictions.jsonl';saved=read_rows(out,repair_tail=True)
  if len(saved)>len(rr):raise ValueError('Excess rows')
  for i,row in enumerate(saved):
   r=rr[i]
   if row.get('modality')!='T' or 'thermal_pixels_sha256' not in row:raise ValueError('Not a thermal prediction')
   if row['index']!=i or row['filename']!=r[0] or row['caption']!=str(r[3]) or row['gt_xyxy']!=gt(r):raise ValueError('Sample mismatch')
   selection=select_region(row['response'],row['candidate_boxes'])
   if any(row.get(k)!=v for k,v in selection.items()):raise ValueError('Selection mismatch')
   expected=selection['pred_xyxy']
   if expected!=row['pred_xyxy']:raise ValueError('Box mapping mismatch')
   iou=box_iou_float32(expected,gt(r)) if expected else 0
   if abs(iou-row['iou'])>1e-5:raise ValueError('IoU mismatch')
  pending.append((ds,sp,rr,total,out,saved))
 if any(len(rows)<len(rr) for ds,sp,rr,total,out,rows in pending):
  for path in (ck,dc):
   integ=json.loads((path/'integrity_verified.json').read_text())
   for name,digest in integ['sha256'].items():
    if file_sha(path/name)!=digest:raise ValueError(f'Weight SHA mismatch {path/name}')
  torch.manual_seed(2026);random.seed(2026);np.random.seed(2026);torch.set_num_threads(4)
  cfg=SLConfig.fromfile(str(cfgpath));cfg.device='cuda';cfg.text_encoder_type=str(ROOT/'checkpoints/bert-base-uncased');det=build_model(cfg)
  state=clean_state_dict(torch.load(dc/'groundingdino_swint_ogc.pth',map_location='cpu',weights_only=False)['model']);loading=det.load_state_dict(state,strict=False)
  if loading.missing_keys or set(loading.unexpected_keys)-{'label_enc.weight','bert.embeddings.position_ids'}:raise RuntimeError(str(loading))
  det.eval().cuda();config=RexSeekQwenConfig.from_pretrained(str(ck));config.mm_vision_tower=str(ROOT/'checkpoints/clip-vit-large-patch14-336')
  tokenizer,model,processor,_=load_rexseek_model(str(ck),device='cuda:0',device_map='auto',config=config,delay_load=False);verify_loaded_weights(model,ck);model.eval();processor,crop=modify_processor_resolution(processor)
  f=official_functions();atomic_json(a.output/'model_runtime.json',dict(detector_loading=str(loading),detector_dtype=str(next(det.parameters()).dtype),rexseek_dtype=str(next(model.parameters()).dtype),processor=processor.to_dict()))
 for ds,sp,rr,total,out,saved in pending:
  out.parent.mkdir(parents=True,exist_ok=True);rows=list(saved);start=time.perf_counter()
  with out.open('a',encoding='utf-8') as stream:
   for i in range(len(saved),len(rr)):
    r=rr[i];phrase=str(r[3]).replace(chr(10),' ').strip()
    image,pixel_sha=thermal_image(image_path(r[0]))
    with torch.inference_mode():boxes=f['inference_gdino'](image,[phrase],det,TEXT_TRESHOLD=.25,BOX_TRESHOLD=.25)
    if len(boxes)>100:raise RuntimeError('More than 100 official candidate boxes exceed released object-token vocabulary; refusing silent truncation')
    if len(boxes):
     question=f'Please detect {phrase} in this image. Answer the question with object indexes.'
     with torch.inference_mode():answer=f['inference_rexseek'](image,processor,tokenizer,model,crop,boxes,question)
     parsed=convert_all_cate_prediction_to_ans(answer);ids=[]
     for tags in parsed.values():
      for tag in tags:
       idx=int(tag[4:-1])
       if 0<=idx<len(boxes) and idx not in ids:ids.append(idx)
    else:answer='';ids=[]
    bb=boxes.detach().cpu().tolist();selection=select_region(answer,bb);pred=selection['pred_xyxy'];iou=box_iou_float32(pred,gt(r)) if pred else 0
    row=dict(modality='T',thermal_pixels_sha256=pixel_sha,index=i,filename=r[0],caption=str(r[3]),input_phrase=str(r[3]),detector_prompt=phrase,width=image.width,height=image.height,gt_xyxy=gt(r),candidate_boxes=bb,selected_indices=ids,**selection,iou=iou,response=answer,no_candidate=not len(bb))
    append_row(stream,row);rows.append(row)
    if (i+1)%20==0 or i+1==len(rr):print(f'{ds}/{sp} {i+1}/{len(rr)} Acc50={100*sum(x["iou"]>=.5 for x in rows)/len(rows):.2f} Acc70={100*sum(x["iou"]>=.7 for x in rows)/len(rows):.2f} invalid={sum(x["pred_xyxy"] is None for x in rows)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
  n=len(rows);metrics.setdefault(ds,{})[sp]=dict(n=n,full_split_n=total,acc50=sum(x['iou']>=.5 for x in rows)/max(n,1),acc70=sum(x['iou']>=.7 for x in rows)/max(n,1),invalid=sum(x['pred_xyxy'] is None for x in rows),resumed_records=len(saved),prediction_file=str(out));atomic_json(a.output/'metrics.json',metrics)
 print('Completed',a.output,flush=True)
if __name__=='__main__':main()
