"""Native Migician MIG-Bench single-image REC with frozen complete RGB+T visual raw sum."""
from pathlib import Path
import threading
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor,Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from migician_protocol import build_messages,build_prompt,parse_response
ROOT=Path(__file__).resolve().parents[1]
def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired feature layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw sum')
    return out
class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=str(device);torch.cuda.set_device(torch.device(device));torch.set_num_threads(4);torch.manual_seed(1234)
        self.processor=AutoProcessor.from_pretrained(ROOT/'checkpoints/migician',local_files_only=True)
        self.model,self.loading=Qwen2VLForConditionalGeneration.from_pretrained(ROOT/'checkpoints/migician',torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map=device,local_files_only=True,output_loading_info=True)
        if any(self.loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError('Checkpoint load mismatch: '+str(self.loading))
        self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved checkpoint parameters')
        if self.model.config._attn_implementation!='flash_attention_2' or self.model.visual.config._attn_implementation!='flash_attention_2':raise ValueError('Original both-branch FA2 required')
        gen=self.model.generation_config
        if not gen.do_sample or gen.top_k!=1 or gen.temperature!=.01 or gen.top_p!=.001 or not self.model.config.use_cache:raise ValueError('Original generation defaults changed')
        self.lock=threading.Lock();self.capture=False;self.captured=None;self.last_fusion_audit={}
    def prepare(self,image,expression):
        messages=build_messages('NATIVE_IMAGE',expression)
        messages[0]['content'][0]['image']=image
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        images,videos=process_vision_info(messages)
        if videos is not None:raise ValueError('Unexpected video')
        inputs=self.processor(text=[prompt],images=images,padding=True,return_tensors='pt').to(self.model.device)
        return inputs,prompt
    @torch.inference_mode()
    def generate(self,inputs):
        generated=self.model.generate(**inputs,max_new_tokens=128);ids=generated[:,inputs.input_ids.shape[1]:]
        response=self.processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        return response,ids[0].cpu().tolist()
    @torch.inference_mode()
    def native(self,image,expression):
        inputs,prompt=self.prepare(image,expression);response,ids=self.generate(inputs)
        return dict(response=response,response_token_ids=ids,completion=response,**parse_response(response,image.width,image.height))
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent runtime call forbidden')
        handles=[];visual=self.model.visual;present='forward' in visual.__dict__;saved=visual.__dict__.get('forward')
        try:
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Stored uint8 repeated3 T and paired source geometry required')
            a,prompt=self.prepare(image,expression);b,tprompt=self.prepare(Image.fromarray(thermal),expression)
            if prompt!=tprompt or set(a)!=set(b):raise ValueError('Paired task differs')
            for key in set(a)-{'pixel_values'}:
                if not torch.equal(a[key],b[key]):raise ValueError('Native paired token/grid fields differ: '+key)
            native=visual.forward;state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,language_prefill_calls=0)
            pos,delta=self.model.get_rope_index(a['input_ids'],image_grid_thw=a['image_grid_thw'],attention_mask=a['attention_mask'])
            def fused(hidden_states,grid_thw):
                if audit['rgb_encoder_calls'] or not torch.equal(hidden_states,a['pixel_values'].to(visual.get_dtype())) or not torch.equal(grid_thw,a['image_grid_thw']):raise ValueError('Unexpected native image invocation')
                x=native(hidden_states,grid_thw=grid_thw);y=native(b['pixel_values'].to(visual.get_dtype()),grid_thw=b['image_grid_thw']);value=raw_sum(x,y)
                state.update(fused=value);audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,raw_sum_exact=torch.equal(value,x+y),feature_shape=list(value.shape))
                if self.capture:state.update(rgb_features=x,thermal_features=y)
                return value
            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]!=a['input_ids'].shape[1]:return
                expected=self.model.model.embed_tokens(a['input_ids']).clone();mask=a['input_ids']==self.model.config.image_token_id
                expected[mask]=state['fused'].to(expected.dtype)
                if not torch.equal(hidden,expected) or not torch.equal(kwargs['position_ids'],pos) or not torch.equal(kwargs['attention_mask'],a['attention_mask']):raise ValueError('Actual language image/text/positions/mask differs')
                if int(mask.sum())!=state['fused'].shape[0]:raise ValueError('Native image tokens do not cover fused features')
                audit['language_prefill_calls']+=1;audit['actual_language_inputs_exact']=True
                if self.capture:state.update(language_input=hidden.clone(),position_ids=kwargs['position_ids'].clone(),attention_mask=kwargs['attention_mask'].clone())
            visual.forward=fused;handles.append(self.model.model.register_forward_pre_hook(language,with_kwargs=True))
            response,ids=self.generate(a)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls']):raise ValueError('Native fusion/prefill calls differ: '+str(audit))
            self.last_fusion_audit=audit
            if self.capture:state.update(inputs=a,thermal_inputs=b);self.captured=state
            return dict(response=response,response_token_ids=ids,completion=response,**parse_response(response,w,h),width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),chat_prompt=prompt,image_grid_thw=a['image_grid_thw'].tolist(),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            if present:visual.forward=saved
            else:visual.__dict__.pop('forward',None)
            self.lock.release()
