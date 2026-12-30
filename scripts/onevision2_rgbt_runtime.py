"""OneVision-2 REC with frozen visual features summed after the merger."""
from pathlib import Path
from contextlib import contextmanager
import threading
import numpy as np
from PIL import Image
import torch
from onevision2_runtime_zenith import Runtime as NativeRuntime,PROMPTS,DECODE,parse_boxes,sample_seed
from onevision2_integrity_zenith import SPECS
ROOT=Path(__file__).resolve().parents[1]

def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired feature layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw sum')
    return out

@contextmanager
def scoped(obj,name,value):
    had=name in obj.__dict__;old=obj.__dict__.get(name);setattr(obj,name,value)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

class Runtime(NativeRuntime):
    def __init__(self,device='cuda:0'):
        super().__init__('onevision2',ROOT/'checkpoints'/SPECS['onevision2']['directory'],device)
        if any(p.is_meta or p.requires_grad for p in self.model.parameters()):raise ValueError('Unresolved/unfrozen weights')
        self.lock=threading.Lock();self.capture=False;self.captured={};self.last_fusion_audit={}

    def prepare(self,image,expression):
        query=PROMPTS['onevision2'].format(expression=expression)
        messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':query}]}]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.processor(text=[prompt],images=[image],return_tensors='pt',padding=True)
        inputs={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in inputs.items()}
        inputs.pop('mm_token_type_ids',None)
        return inputs,prompt

    @torch.inference_mode()
    def native(self,path,expression,seed):return NativeRuntime.__call__(self,path,expression,seed)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression,seed):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent RGB-T calls unsupported')
        handles=[]
        try:
            with Image.open(rgb_path) as im:image=im.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Stored repeated3 uint8 T and paired geometry required')
            a,prompt=self.prepare(image,expression);b,tprompt=self.prepare(Image.fromarray(thermal),expression)
            if prompt!=tprompt or set(a)!=set(b):raise ValueError('Paired native tasks differ')
            for key in set(a)-{'pixel_values'}:
                if not torch.is_tensor(a[key]) or not torch.equal(a[key],b[key]):raise ValueError('Paired text/grid/position field differs: '+key)
            if a['pixel_values'].shape!=b['pixel_values'].shape:raise ValueError('Paired patch layout differs')
            core=self.model.model;native=core.get_image_features;state={}
            audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,language_prefill_calls=0)
            def fused(pixel_values,image_grid_thw=None,patch_positions=None):
                if audit['rgb_encoder_calls'] or not torch.equal(pixel_values,a['pixel_values']) or not torch.equal(image_grid_thw,a['image_grid_thw']) or not torch.equal(patch_positions,a['patch_positions']):raise ValueError('Actual native RGB pixels/grid/positions differ')
                x=native(pixel_values,image_grid_thw,patch_positions=patch_positions)
                y=native(b['pixel_values'],b['image_grid_thw'],patch_positions=b['patch_positions'])
                if len(x)!=1 or len(y)!=1:raise ValueError('Expected one native image feature list')
                value=raw_sum(x[0],y[0]);state['fused']=value
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,raw_sum_exact=torch.equal(value,x[0]+y[0]),feature_shape=list(value.shape),packed_grid_positions_exact=True)
                if self.capture:state.update(rgb_features=x[0],thermal_features=y[0])
                return [value]
            def language(module,args,kw):
                hidden=kw.get('inputs_embeds')
                if hidden is None or hidden.shape[1]!=a['input_ids'].shape[1]:return
                expected=self.model.get_input_embeddings()(a['input_ids']).clone();mask=a['input_ids']==self.model.config.image_token_id
                if int(mask.sum())!=state['fused'].shape[0]:raise ValueError('Visual feature/token count differs')
                expected[mask]=state['fused'].to(expected.dtype)
                positions=a['attention_mask'].long().cumsum(-1)-1;positions.masked_fill_(a['attention_mask']==0,1)
                if not torch.equal(hidden,expected) or not torch.equal(kw['position_ids'],positions) or not torch.equal(kw['attention_mask'],a['attention_mask']):raise ValueError('Actual language fused image/text/1Dpositions/mask differs')
                if kw.get('use_cache') is not True:raise ValueError('Native autoregressive cache changed')
                audit['language_prefill_calls']+=1;audit['actual_language_inputs_exact']=True
                if self.capture:state.update(language_input=hidden.clone(),position_ids=kw['position_ids'].clone(),attention_mask=kw['attention_mask'].clone())
            handles.append(core.language_model.register_forward_pre_hook(language,with_kwargs=True))
            with scoped(core,'get_image_features',fused):result=NativeRuntime.__call__(self,rgb_path,expression,seed)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls']):raise ValueError('Native encoder/prefill call counts differ: '+str(audit))
            self.last_fusion_audit=audit
            if self.capture:state.update(inputs=a,thermal_inputs=b,chat_prompt=prompt);self.captured=state
            return dict(**result,width=w,height=h,input_phrase=expression,task_prompt=result['query'],chat_prompt=prompt,fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            self.lock.release()
