import ast,json,re,math,importlib.util
from pathlib import Path
import torch
from PIL import Image
class Runtime:
 def __init__(self,checkpoint,device,root):
  from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
  self.device=torch.device(device);torch.cuda.set_device(self.device)
  spec=importlib.util.spec_from_file_location('official_artemis',Path(root)/'vendor/Artemis_zenith/infer_artemis.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);self.build_prompt=mod.build_prompt
  self.model,info=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(checkpoint),torch_dtype=torch.bfloat16,device_map=str(self.device),attn_implementation='flash_attention_2',local_files_only=True,output_loading_info=True)
  if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise ValueError(info)
  self.model.eval().requires_grad_(False)
  self.processor=AutoProcessor.from_pretrained(str(checkpoint),use_fast=True,min_pixels=56*56,max_pixels=14*14*4*1280,local_files_only=True)
  self.processor.tokenizer.pad_token=self.processor.tokenizer.eos_token;self.processor.tokenizer.padding_side='left'
  self.loading=dict(checkpoint=str(checkpoint),loading_info=info,dtype='BF16',attention='flash_attention_2')
 def __call__(self,path,phrase):
  from qwen_vl_utils import process_vision_info
  image=Image.open(path).convert('RGB');w,h=image.size
  messages=[dict(role='user',content=[dict(type='image',image=str(path)),dict(type='text',text=self.build_prompt(phrase,'grounding'))])]
  text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  images,videos=process_vision_info(messages)
  inputs=self.processor(text=[text],images=images,videos=videos,padding=True,return_tensors='pt').to(self.device,dtype=torch.bfloat16)
  gh,gw=map(int,inputs.image_grid_thw[0][-2:].tolist());ih,iw=gh*14,gw*14
  with torch.inference_mode():out=self.model.generate(**inputs,use_cache=True,max_new_tokens=1024,do_sample=False)
  raw=self.processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
  answer=re.search(r'<answer>(.*?)</answer>',raw,re.S);boxes=[]
  if answer:
   try:
    value=json.loads(answer.group(1));value=[value] if isinstance(value,dict) else value
    for item in value:
     b=list(map(float,item['bbox']));b=[b[0]*w/iw,b[1]*h/ih,b[2]*w/iw,b[3]*h/ih]
     if all(math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h:boxes.append(b)
   except (ValueError,TypeError,KeyError):pass
  return dict(pred_xyxy=boxes[0] if boxes else None,candidate_boxes=boxes,response=raw,parse_error=None if boxes else 'invalid_final_answer',processed_size=[iw,ih])
