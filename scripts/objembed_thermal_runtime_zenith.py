from pathlib import Path
import os,hashlib
import numpy as np
from PIL import Image
from objembed_runtime import ObjEmbedRuntime as RGBRuntime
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
 cache=ROOT/'runs/task_tmp/objembed_t_pixels';cache.mkdir(parents=True,exist_ok=True)
 p=cache/(h+f'_{a.shape[1]}x{a.shape[0]}.png')
 if not p.exists():
  tmp=p.with_suffix('.tmp.png');Image.fromarray(a).save(tmp);tmp.replace(p)
 return p,h
class ObjEmbedRuntime(RGBRuntime):
 def __call__(self,image,filename,expression,source_path):
  png,h=thermal_png(source_path)
  with Image.open(png) as im:thermal=im.copy()
  if thermal.size!=image.size:raise ValueError('Thermal size changed')
  # Both the native Base-Uni file loader and ObjEmbed PIL path get identical T.
  return dict(super().__call__(thermal,filename,expression,png),modality='T',thermal_pixels_sha256=h)
