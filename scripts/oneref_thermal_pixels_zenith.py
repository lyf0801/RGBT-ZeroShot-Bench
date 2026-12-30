from pathlib import Path
import os,hashlib
import numpy as np
from PIL import Image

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
 cache=ROOT/'runs/task_tmp/oneref_t_pixels';cache.mkdir(parents=True,exist_ok=True)
 p=cache/(h+f'_{a.shape[1]}x{a.shape[0]}.png')
 if not p.exists():
  tmp=p.with_suffix('.tmp.png');Image.fromarray(a).save(tmp);tmp.replace(p)
 return p,h
def thermal_image(path):
 p,h=thermal_png(path)
 with Image.open(p) as im:return im.copy(),h
