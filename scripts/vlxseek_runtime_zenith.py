import sys,json,math
from pathlib import Path
import torch
from PIL import Image
class Runtime:
 def __init__(self,checkpoint,device,root):
  root=Path(root);self.device=torch.device(device);torch.cuda.set_device(self.device)
  sys.path.insert(0,str(root/'vendor/VLXSeek_zenith'))
  from vlx_seek_worker import VLXSeekWorker
  import importlib.util
  spec=importlib.util.spec_from_file_location('official_vlx_cli',root/'vendor/VLXSeek_zenith/inference.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  self.proposals=mod.load_wedetect_proposals;self.detector=str(root/'checkpoints/wedetect-base-uni/wedetect_base_uni.pth')
  from vlx_seek.models.vlx_seek_1_5 import VLXSeek1_5ForCausalLM
  cls=VLXSeek1_5ForCausalLM;original=cls.from_pretrained;captured={}
  def checked_load(*args,**kwargs):
   kwargs['output_loading_info']=True
   model,info=original(*args,**kwargs);captured.update(info)
   if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise ValueError(info)
   return model
  cls.from_pretrained=staticmethod(checked_load)
  try:self.worker=VLXSeekWorker(str(checkpoint),device=str(self.device))
  finally:cls.from_pretrained=original
  self.worker.model.eval().requires_grad_(False)
  if any(p.is_meta for p in self.worker.model.parameters()):raise ValueError('unloaded meta parameters')
  from safetensors import safe_open
  params=dict(self.worker.model.named_parameters());verified=[]
  with safe_open(str(checkpoint/'model.safetensors'),framework='pt',device='cpu') as f:
   keys=f.keys()
   for prefix in ['model.language_model.','model.vision_tower.','model.vision_tower_aux.','model.mm_projector_aux.']:
    key=next(k for k in keys if k.startswith(prefix) and k.endswith('weight') and k in params)
    if not torch.equal(params[key].detach().cpu(),f.get_tensor(key).to(params[key].dtype)):raise ValueError('Checkpoint tensor mismatch: '+key)
    verified.append(key)
  clean={k:(sorted(v) if isinstance(v,set) else v) for k,v in captured.items()}
  self.loading=dict(checkpoint=str(checkpoint),loading_info=clean,representative_tensor_equality=verified,proposal_checkpoint=self.detector,official_pipeline='WeDetect-Base-Uni + VLX-Seek grounding_single',dtype='BF16',attention='flash_attention_2')
 def __call__(self,path,phrase):
  image=Image.open(path).convert('RGB')
  boxes=self.proposals(image,self.detector,device=self.device)
  result=self.worker.ground(image,boxes,phrase,temperature=0.,top_p=1.,max_new_tokens=2048)
  candidates=[]
  for item in result.get('result_bbox_list',[]):
   b=[float(item[k]) for k in ['xmin','ymin','xmax','ymax']]
   if all(math.isfinite(v) for v in b) and 0<=b[0]<b[2]<=image.width and 0<=b[1]<b[3]<=image.height:candidates.append(b)
  return dict(pred_xyxy=candidates[0] if candidates else None,candidate_boxes=candidates,response=result['answer'],parse_error=None if candidates else 'no_selected_region',proposal_boxes=boxes,prompt_tokens=result['prompt_tokens'],completion_tokens=result['completion_tokens'])
