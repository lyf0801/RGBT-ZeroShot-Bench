"""Frozen Jag: raw RGB+T merged vision tokens, original single-forward box head."""
import copy
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from jag.predict import GroundingPredictor, inference_inputs, prediction_to_result
from jag.model import last_valid_pool

ROOT=Path(__file__).resolve().parents[1]
PROMPT='Locate the object described by: {expression}'
def build_prompt(expression):return PROMPT.format(expression=expression.strip())
def raw_sum(a,b):
    if (a.shape,a.dtype,a.device)!=(b.shape,b.dtype,b.device):raise ValueError('Paired native feature layouts differ')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual features')
    result=a+b
    if not torch.isfinite(result).all():raise ValueError('Nonfinite raw sum')
    return result

class Runtime:
    def __init__(self,device='cuda:0'):
        self.native=GroundingPredictor.from_checkpoint(ROOT/'checkpoints/jag',device=device,weight_dtype='fp32',max_pixels=262144,max_length=2048)
        self.model=self.native.model;self.processor=self.native.processor;self.device=self.native.device
        self.model.requires_grad_(False).eval()
        if any(p.dtype!=torch.float32 for p in self.model.parameters()):raise ValueError('Native FP32 weights required')
        self.lock=threading.Lock();self.capture=False;self.captured=None;self.last_fusion_audit={}
        self.loading={'strict_checked_by_original_GroundingPredictor':True}

    def inputs(self,image,expression):
        inputs=inference_inputs(self.processor,image,expression,262144,2048)
        return {k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        with Image.open(rgb_path) as source:image=source.convert('RGB')
        w,h=image.size
        if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired thermal repeat3 required')
        if not self.lock.acquire(False):raise RuntimeError('Concurrent/reentrant Jag request forbidden')
        core=self.model.backbone;native=core.get_image_features
        saved=('get_image_features' in core.__dict__,core.__dict__.get('get_image_features'));handles=[]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval required')
            a=self.inputs(image,expression);b=self.inputs(Image.fromarray(thermal),expression)
            if set(a)!=set(b):raise ValueError('Paired native inputs differ')
            for k in set(a)-{'pixel_values'}:
                if not torch.equal(a[k],b[k]):raise ValueError('Paired native token/grid field differs: '+k)
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_calls=0,head_calls=0)
            def features(pixel_values,image_grid_thw=None,**kwargs):
                if audit['fusion_calls'] or not torch.equal(pixel_values,a['pixel_values']) or not torch.equal(image_grid_thw,a['image_grid_thw']):raise ValueError('Unexpected image prefill')
                av=native(pixel_values,image_grid_thw,**kwargs);bv=native(b['pixel_values'],b['image_grid_thw'],**kwargs)
                if len(av.pooler_output)!=1 or len(bv.pooler_output)!=1:raise ValueError('Exactly one image expected')
                fused=raw_sum(av.pooler_output[0],bv.pooler_output[0]);result=copy.copy(av);result.pooler_output=(fused,)
                state['fused']=fused
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,av.pooler_output[0]+bv.pooler_output[0]),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),grid=image_grid_thw.tolist())
                if self.capture:state.update(rgb_feature=av.pooler_output[0].clone(),thermal_feature=bv.pooler_output[0].clone())
                return result
            def language(module,args,kwargs):
                mask=a['input_ids']==core.config.image_token_id;hidden=kwargs['inputs_embeds'];original=core.get_input_embeddings()(a['input_ids'])
                positions,_=core.get_rope_index(input_ids=a['input_ids'],mm_token_type_ids=a['mm_token_type_ids'],image_grid_thw=a['image_grid_thw'],attention_mask=a['attention_mask'])
                audit.update(language_calls=audit['language_calls']+1,language_image_slots_exact=torch.equal(hidden[mask],state['fused'].to(hidden.dtype)),nonimage_slots_native=torch.equal(hidden[~mask],original[~mask]),native_positions_equal=torch.equal(kwargs['position_ids'],positions),native_attention_mask_equal=torch.equal(kwargs['attention_mask'],a['attention_mask']))
                if not all(audit[k] for k in ['language_image_slots_exact','nonimage_slots_native','native_positions_equal','native_attention_mask_equal']):raise ValueError('Actual native language inputs differ')
                if self.capture:state.update(language_input=hidden.clone(),positions=kwargs['position_ids'].clone())
            def language_output(module,args,output):state['hidden']=output.last_hidden_state
            def head(module,args):
                expected=last_valid_pool(state['hidden'],a['attention_mask']).float()
                audit.update(head_calls=audit['head_calls']+1,native_last_valid_pool_exact=torch.equal(args[0],expected),head_input_dtype=str(args[0].dtype),head_autocast_disabled=not torch.is_autocast_enabled('cuda'))
                if not audit['native_last_valid_pool_exact'] or not audit['head_autocast_disabled']:raise ValueError('Native FP32 head boundary differs')
            handles.extend([core.language_model.register_forward_pre_hook(language,with_kwargs=True),core.language_model.register_forward_hook(language_output),self.model.bbox_head.register_forward_pre_hook(head)])
            core.get_image_features=features
            with torch.autocast('cuda',dtype=torch.bfloat16):output=self.model(**a)
            if output.logits.shape!=(1,4) or any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_calls','head_calls']):raise ValueError('Native forward call counts differ')
            result=prediction_to_result(output.logits[0],image.size)
            if self.capture:
                state.update(inputs=a,thermal_inputs=b,logits=output.logits.clone());self.captured=state
            self.last_fusion_audit=audit
            return dict(**result,pred_xyxy=result['bbox_xyxy'],input_phrase=expression,query=build_prompt(expression),fusion_audit=audit,image_grid_thw=a['image_grid_thw'].tolist(),input_tokens=int(a['input_ids'].shape[1]))
        finally:
            for handle in handles:handle.remove()
            if saved[0]:core.get_image_features=saved[1]
            else:del core.get_image_features
            self.lock.release()
