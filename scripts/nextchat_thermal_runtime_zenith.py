from pathlib import Path
import os,hashlib
import numpy as np
from PIL import Image
from nextchat_runtime import NextChatRuntime as RGBRuntime,REPO_COMMIT,WEIGHT_REVISION,CLIP_REVISION
ROOT=Path(__file__).resolve().parents[1]
def resolve_image(root,name):
 p=root/'rgbtvg/rgbtvg-images/all/ir'/name
 if p.is_file():return p
 if p.is_symlink():
  t=os.readlink(p)
  if t.startswith('../../'):
   q=ROOT.parents[1]/t[len('../../'):]
   if q.is_file():return q
 raise FileNotFoundError(p)
def thermal_png(path):
 with Image.open(path) as im:a=np.asarray(im)
 if a.ndim==3:a=a[...,0]
 if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('Expected uint8 thermal channel')
 a=np.ascontiguousarray(np.repeat(a[...,None],3,axis=2));h=hashlib.sha256(a.tobytes()).hexdigest()
 cache=ROOT/'runs/task_tmp/nextchat_t_pixels';cache.mkdir(parents=True,exist_ok=True)
 p=cache/(h+f'_{a.shape[1]}x{a.shape[0]}.png')
 if not p.exists():
  tmp=p.with_suffix('.tmp.png');Image.fromarray(a).save(tmp);tmp.replace(p)
 return p,h
class NextChatRuntime(RGBRuntime):
 def __init__(self,*args,**kwargs):
  # Upstream builder writes param.json relative to cwd; isolate that diagnostic.
  work=ROOT/'runs/task_tmp/nextchat_t_loader';work.mkdir(parents=True,exist_ok=True)
  previous=Path.cwd()
  try:
   os.chdir(work)
   super().__init__(*args,**kwargs)
  finally:os.chdir(previous)

 def __call__(self,path,phrase):
  p,h=thermal_png(path)
  return dict(super().__call__(p,phrase),modality='T',thermal_pixels_sha256=h)
