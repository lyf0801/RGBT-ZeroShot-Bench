#!/usr/bin/env python3
"""Evaluate LocateAnything on RGB or thermal images with the original referring expression."""
import argparse, ast, fcntl, hashlib, importlib.metadata, json, math, os
from pathlib import Path
import random, re, tempfile, time, struct
ROOT=Path(__file__).resolve().parents[1]
DATASETS=('rgbtvg_flir','rgbtvg_m3fd','rgbtvg_mfad')
SPLITS=('train','val','test','testA','testB','testC')
REVISION='c32291ca5e996f5a7a485845b4f57a233936bba0'
AUTHOR_README_SHA256='761d6cd50b579b7a178a6976222484769b049f91dd937cdde39e5ef9d7d3abb7'
from rec_paths import output_path
PROMPT='Locate a single instance that matches the following description: {expression}.'
GENERATION=dict(generation_mode='hybrid',max_new_tokens=2048,temperature=.7,do_sample=True,top_p=.9,repetition_penalty=1.1,use_cache=True)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def checkpoint_shapes(checkpoint):
 shapes={}
 for path in sorted(Path(checkpoint).glob('*.safetensors')):
  with path.open('rb') as f:
   size=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(size))
  for key,value in header.items():
   if key=='__metadata__':continue
   if key in shapes:raise ValueError('Duplicate checkpoint tensor: '+key)
   shapes[key]=value['shape']
 return shapes
def verify_loaded_shapes(model,checkpoint):
 expected=checkpoint_shapes(checkpoint);actual=model.state_dict()
 unexpected=sorted(set(expected)-set(actual));mismatched={k:[expected[k],list(actual[k].shape)] for k in set(expected)&set(actual) if expected[k]!=list(actual[k].shape)}
 missing=sorted(set(actual)-set(expected));tied=[];present_pointers={v.data_ptr() for k,v in actual.items() if k in expected}
 for key in list(missing):
  if actual[key].data_ptr() in present_pointers:tied.append(key);missing.remove(key)
 result=dict(checkpoint_tensors=len(expected),model_state_tensors=len(actual),unexpected=unexpected,missing=missing,mismatched=mismatched,tied_omissions=tied,model_eval=not model.training)
 if unexpected or missing or mismatched or model.training:raise ValueError('Strict loaded shape/key audit failed: '+json.dumps(result))
 return result
def canonical_hash(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
 try:
  with os.fdopen(fd,'w',encoding='utf8') as f:
   json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
  os.replace(name,path);directory=os.open(path.parent,os.O_DIRECTORY)
  try:os.fsync(directory)
  finally:os.close(directory)
 finally:
  if os.path.exists(name):os.unlink(name)
def author_worker_ast(checkpoint):
 fence=chr(96)*3
 for block in re.findall(fence+r'python\s*\n(.*?)'+fence,(Path(checkpoint)/'README.md').read_text(),re.S):
  classes=[n for n in ast.parse(block).body if isinstance(n,ast.ClassDef) and n.name=='LocateAnythingWorker']
  if classes:return classes[0]
 raise ValueError('Pinned model card has no LocateAnythingWorker')
def author_functions(checkpoint):
 from PIL import Image
 methods=[n for n in author_worker_ast(checkpoint).body if isinstance(n,ast.FunctionDef) and n.name in ('ground_single','parse_boxes')]
 if len(methods)!=2:raise ValueError('Author ground_single/parse_boxes missing')
 cls=ast.ClassDef(name='AuthorFunctions',bases=[],keywords=[],body=methods,decorator_list=[]);ns={'re':re,'Image':Image}
 exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(Path(checkpoint)/'README.md'),'exec'),ns)
 return ns['AuthorFunctions']
def seed_for(ds,sp,index,filename,expression,seed):
 # Modality omitted for paired RGB/T random seeds.
 return int(canonical_hash([seed,ds,sp,index,filename,expression])[:8],16)
def image_path(root,filename,modality):
 p=Path(root)/'rgbtvg/rgbtvg-images/all'/('rgb' if modality=='rgb' else 'ir')/filename
 if p.is_file():return p
 if p.is_symlink():
  target=os.readlink(p)
  for home in ('../../','../../'):
   if target.startswith(home):
    q=ROOT.parents[1]/target[len(home):]
    if q.is_file():return q
 raise FileNotFoundError(p)
def read_image(path,modality):
 import numpy as np
 from PIL import Image
 with Image.open(path) as source:
  if modality=='rgb':image=source.convert('RGB')
  else:
   a=np.asarray(source)
   if a.ndim==3:a=a[...,0]
   if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError(f'Expected stored uint8 thermal channel: {path}')
   image=Image.fromarray(np.repeat(a[...,None],3,axis=-1))
 a=np.ascontiguousarray(np.asarray(image))
 return image,hashlib.sha256(a.tobytes()).hexdigest()
def select_box(answer,width,height,functions):
 # Native parser preserves response order; benchmark submits the FIRST box only.
 # Invalid first box is a miss, never choose another box using GT or validity.
 candidates=functions.parse_boxes(answer,width,height)
 if not candidates:return None,candidates,'no_box'
 box=[float(candidates[0][k]) for k in ('x1','y1','x2','y2')]
 if not(all(math.isfinite(v) for v in box) and 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):return None,candidates,'invalid_coordinates'
 return box,candidates,None
def iou(box,gt):
 if box is None:return 0.
 import numpy as np
 a,b=np.asarray(box,dtype=np.float32),np.asarray(gt,dtype=np.float32)
 inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
 aa,bb=np.maximum(a[2:]-a[:2],0).prod(),np.maximum(b[2:]-b[:2],0).prod()
 return float(inter/np.maximum(aa+bb-inter,np.float32(1e-8)))
def identity(record,index,modality):
 x,y,w,h=map(float,record[2])
 if not all(math.isfinite(v) for v in (x,y,w,h)) or w<=0 or h<=0:raise ValueError('Invalid annotation box')
 return dict(index=index,filename=str(record[0]),caption=str(record[3]),gt_xyxy=[x,y,x+w,y+h],modality=modality)
def inspect_rows(path,records,modality,repair_tail,functions=None):
 rows=[]
 if not path.exists():return rows
 with path.open('r+b' if repair_tail else 'rb') as f:
  while True:
   offset=f.tell();line=f.readline()
   if not line:break
   try:
    row=json.loads(line)
    if not isinstance(row,dict):raise ValueError('Expected object')
   except (ValueError,UnicodeDecodeError):
    if repair_tail and not line.endswith(b'\n') and not f.read(1):f.seek(offset);f.truncate();f.flush();os.fsync(f.fileno());break
    raise ValueError(f'Corrupt complete record at {path}:{len(rows)}')
   i=len(rows)
   if i>=len(records):raise ValueError(f'Too many rows: {path}')
   expected=identity(records[i],i,modality)
   if any(row.get(k)!=v for k,v in expected.items()):raise ValueError(f'Resume identity mismatch at {path}:{i}')
   if row.get('task_prompt')!=PROMPT.format(expression=str(records[i][3])):raise ValueError(f'Resume prompt mismatch at {path}:{i}')
   if functions is not None:
    pred,candidates,error=select_box(row.get('raw_answer',''),row['width'],row['height'],functions)
    if (row.get('pred_xyxy'),row.get('candidate_boxes'),row.get('parse_error'))!=(pred,candidates,error):raise ValueError(f'Cached raw-answer parser mismatch at {path}:{i}')
   if abs(float(row.get('iou',-1))-iou(row.get('pred_xyxy'),expected['gt_xyxy']))>1e-6:raise ValueError(f'Cached IoU mismatch at {path}:{i}')
   rows.append(row)
   if not line.endswith(b'\n'):
    if not repair_tail:raise ValueError('Unterminated final record: '+str(path))
    f.seek(0,2);f.write(b'\n');f.flush();os.fsync(f.fileno())
 return rows
def summary(rows,total):
 n=len(rows);a=sum(r['iou']>=.5 for r in rows);b=sum(r['iou']>=.7 for r in rows)
 return dict(n=n,full_split_n=total,complete=n==total,correct50=a,correct70=b,acc50=a/max(n,1),acc70=b/max(n,1),invalid=sum(r['pred_xyxy'] is None for r in rows),mean_iou=sum(r['iou'] for r in rows)/max(n,1))
class Runtime:
 def __init__(self,checkpoint,device):
  import torch
  from PIL import Image
  from transformers import AutoModel,AutoTokenizer,AutoProcessor
  ns=dict(torch=torch,re=re,Image=Image,AutoModel=AutoModel,AutoTokenizer=AutoTokenizer,AutoProcessor=AutoProcessor);node=author_worker_ast(checkpoint)
  exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(checkpoint/'README.md'),'exec'),ns)
  self.worker=ns['LocateAnythingWorker'](str(checkpoint),device=device,dtype=torch.bfloat16 if 'cuda' in device else torch.float32)
  self.worker.model.requires_grad_(False);self.torch=torch
  self.loading=verify_loaded_shapes(self.worker.model,checkpoint)
  print('Native worker strict shape/key load audit: '+json.dumps(self.loading),flush=True)
 def __call__(self,path,expression,modality,seed):
  import numpy as np
  image,pixel_hash=read_image(path,modality);random.seed(seed);np.random.seed(seed);self.torch.manual_seed(seed)
  if 'cuda' in self.worker.device:self.torch.cuda.manual_seed_all(seed)
  started=time.perf_counter()
  with self.torch.inference_mode():result=self.worker.ground_single(image,expression,verbose=False)
  answer=result['answer']
  if not isinstance(answer,str):raise TypeError('Unexpected native answer type: '+str(type(answer)))
  pred,boxes,error=select_box(answer,*image.size,self.worker);task_prompt=PROMPT.format(expression=expression)
  messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':task_prompt}]}]
  prompt=self.worker.processor.py_apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  return dict(pred_xyxy=pred,candidate_boxes=boxes,parse_error=error,raw_answer=answer,task_prompt=task_prompt,prompt=prompt,width=image.width,height=image.height,input_pixels_sha256=pixel_hash,sample_seed=seed,host_call_seconds=time.perf_counter()-started,timing_note='host call, not synchronized efficiency benchmark')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--modality',choices=('rgb','t'),required=True)
 p.add_argument('--data-root',type=Path,default=ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG/image_data');p.add_argument('--split-root',type=Path,default=ROOT.parents[1]/'RGBTGrounding/dataset_and_pretrain_model/datasets/VG/ref_data_shuffled')
 p.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/locateanything-3b');p.add_argument('--output',type=Path);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--splits',nargs='+',choices=SPLITS,default=list(SPLITS));p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=2026);p.add_argument('--limit',type=int);p.add_argument('--check-only',action='store_true');a=p.parse_args()
 if a.limit is not None and a.limit<1:p.error('--limit must be positive')
 if len(set(a.datasets))!=len(a.datasets) or len(set(a.splits))!=len(a.splits):p.error('Duplicate datasets/splits are not allowed')
 if a.checkpoint.resolve()!=(ROOT/'checkpoints/locateanything-3b').resolve():p.error('Use existing pinned official checkpoint')
 out=output_path(ROOT,'locateanything',a.modality,a.output,a.limit,p)
 import torch
 torch.set_num_threads(4);integrity=json.loads((a.checkpoint/'integrity_verified.json').read_text())
 if integrity.get('revision')!=REVISION or integrity.get('repo')!='nvidia/LocateAnything-3B':raise ValueError('Pinned checkpoint identity mismatch')
 if not a.check_only:
  for f,h in integrity['sha256'].items():
   if sha(a.checkpoint/f)!=h:raise ValueError('Checkpoint SHA mismatch: '+f)
 if sha(a.checkpoint/'README.md')!=AUTHOR_README_SHA256:raise ValueError('Pinned author worker README changed')
 functions=author_functions(a.checkpoint)
 class Capture:
  def predict(self,image,question,**kwargs):return question
 if functions.ground_single(Capture(),None,'Mixed CASE / Car')!=PROMPT.format(expression='Mixed CASE / Car'):raise ValueError('Author prompt drift')
 plans=[];annotations={}
 for ds in a.datasets:
  for sp in a.splits:
   ann=a.split_root/ds/f'{ds}_{sp}.pth';records=torch.load(ann,map_location='cpu',weights_only=False);total=len(records);records=records[:a.limit] if a.limit else records
   for r in records:
    identity(r,0,a.modality)
    if not str(r[3]).strip():raise ValueError('Empty referring expression')
    image_path(a.data_root,r[0],a.modality)
   annotations[f'{ds}/{sp}']=dict(sha256=sha(ann),full_n=total,selected_n=len(records));plans.append((ds,sp,records,total))
 print(f'Preflight passed: {len(plans)} splits, {sum(len(z[2]) for z in plans)} records; modality={a.modality}',flush=True)
 bundle={f.name:sha(f) for f in a.checkpoint.iterdir() if f.is_file() and (f.suffix in ('.py','.json') or f.name=='README.md')}
 shared=dict(model='nvidia/LocateAnything-3B',revision=REVISION,weight_sha256=integrity['sha256'],official_bundle_sha256=bundle,evaluator_sha256=sha(Path(__file__)),prompt=PROMPT,expression_normalization='none; preserve original case and whitespace',generation=GENERATION,seed=a.seed,seed_identity='seed,dataset,split,index,filename,raw expression; modality omitted',precision='BF16 CUDA / FP32 CPU; author worker default',preprocessing='original-size PIL RGB -> unchanged official processor; no external resize/padding',author_worker='AST-exact class from pinned checkpoint README.md',selection='author parse_boxes -> first returned box in raw order; invalid first is miss, no fallback; benchmark single-box adaptation, no GT',annotations=annotations,datasets=a.datasets,splits=a.splits,limit=a.limit)
 protocol=dict(shared,paired_protocol_sha256=canonical_hash(shared),modality=a.modality,input_pixels='original RGB' if a.modality=='rgb' else 'stored uint8 thermal first channel repeated three times; no color map/resize',environment={k:importlib.metadata.version(k) for k in ('torch','transformers','numpy','Pillow')})
 if a.check_only:print(json.dumps(dict(check_only=True,paired_protocol_sha256=protocol['paired_protocol_sha256'],output=str(out)),ensure_ascii=False),flush=True);return
 out.mkdir(parents=True,exist_ok=True)
 with (out/'.writer.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise RuntimeError('Another writer holds '+str(out)) from None
  mp=out/'protocol.json'
  if mp.exists():
   if json.loads(mp.read_text())!=protocol:raise ValueError('Protocol mismatch; preserve output and audit differences')
  else:
   if any(out.glob('*/*predictions.jsonl')):raise ValueError('Predictions without protocol')
   atomic_json(mp,protocol)
  runtime=None;metrics={}
  for ds,sp,records,total in plans:
   f=out/ds/f'{sp}_predictions.jsonl';f.parent.mkdir(parents=True,exist_ok=True);rows=inspect_rows(f,records,a.modality,repair_tail=True,functions=functions)
   print(f'{ds}/{sp}: resuming {len(rows)}/{len(records)}',flush=True)
   if len(rows)<len(records) and runtime is None:
    runtime=Runtime(a.checkpoint,a.device);atomic_json(out/'loading_audit.json',runtime.loading)
   started=time.perf_counter()
   with f.open('a',encoding='utf8') as stream:
    for i in range(len(rows),len(records)):
     r=records[i];seed=seed_for(ds,sp,i,str(r[0]),str(r[3]),a.seed);result=runtime(image_path(a.data_root,r[0],a.modality),str(r[3]),a.modality,seed);row=dict(identity(r,i,a.modality),**result);row['iou']=iou(row['pred_xyxy'],row['gt_xyxy'])
     stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno());rows.append(row)
     if (i+1)%20==0 or i+1==len(records):
      m=summary(rows,total);print(f'{ds}/{sp} {i+1}/{len(records)} Acc50={100*m["acc50"]:.2f} Acc70={100*m["acc70"]:.2f} invalid={m["invalid"]} elapsed={time.perf_counter()-started:.1f}s',flush=True)
   metrics.setdefault(ds,{})[sp]=dict(summary(rows,total),prediction_file=str(f));atomic_json(out/'metrics.json',metrics)
  print('Completed evaluation: '+str(out),flush=True)
if __name__=='__main__':main()
