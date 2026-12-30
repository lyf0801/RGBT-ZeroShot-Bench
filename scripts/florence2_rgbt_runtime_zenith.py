"""Florence-2 frozen RGB-T raw visual-token sum before joint seq2seq encoding.

Native _encode_image includes image/temporal positions, both configured feature
sources, projection and LayerNorm. Both complete outputs are added verbatim.
No text-conditioned encoder states or token IDs are ever added.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import threading

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from florence2_inputs import prepare_inputs
from florence2_protocol import TASK, build_prompt, parse_postprocessed


def validate_pair(image, thermal):
    if not isinstance(image, Image.Image) or image.mode != 'RGB':
        raise TypeError('Expected original PIL RGB image')
    if not isinstance(thermal,np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be stored uint8 pixels')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or image.size != (thermal.shape[1],thermal.shape[0]):
        raise ValueError('Original RGB/T dimensions must agree; no silent warp')
    if not (np.array_equal(thermal[...,0],thermal[...,1]) and np.array_equal(thermal[...,0],thermal[...,2])):
        raise ValueError('Thermal must repeat its stored first channel exactly')


def raw_sum(rgb, thermal):
    if rgb.shape != thermal.shape or tuple(rgb.shape) != (1,577,1024):
        raise ValueError('Expected matching native spatial_avg_pool + temporal_avg_pool tokens')
    if rgb.dtype != torch.float16 or thermal.dtype != rgb.dtype or thermal.device != rgb.device:
        raise ValueError('Both branches must retain native FP16 and device')
    fused=rgb+thermal
    if not torch.isfinite(fused).all():
        raise ValueError('Nonfinite raw sum; no averaging or clamping')
    return fused


@contextmanager
def paired_encoding(model,thermal_pixels,state,tensors):
    original=model._encode_image
    had='_encode_image' in model.__dict__;previous=model.__dict__.get('_encode_image')
    thermal=original(thermal_pixels);state['thermal_encoder_calls']+=1
    tensors['thermal_feature']=thermal
    def encode(rgb_pixels):
        if state['rgb_encoder_calls']:
            raise RuntimeError('Image encoding repeated during cached decoding')
        if rgb_pixels.shape != thermal_pixels.shape or rgb_pixels.dtype != thermal_pixels.dtype or rgb_pixels.device != thermal_pixels.device:
            raise ValueError('Native processor geometry/dtype/device differs')
        rgb=original(rgb_pixels);state['rgb_encoder_calls']+=1
        tensors['rgb_feature']=rgb;tensors['fused_feature']=raw_sum(rgb,thermal)
        state['fusion_calls']+=1
        return tensors['fused_feature']
    model._encode_image=encode
    try:
        yield
    finally:
        if had:model._encode_image=previous
        else:delattr(model,'_encode_image')


class Runtime:
    def __init__(self,model_path,device):
        self.device=torch.device(device)
        if self.device.type=='cuda':torch.cuda.set_device(self.device)
        self.processor=AutoProcessor.from_pretrained(model_path,trust_remote_code=True,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(model_path,trust_remote_code=True,local_files_only=True,torch_dtype=torch.float16,use_safetensors=True).to(self.device).eval().requires_grad_(False)
        config=self.model.config
        if (config.text_config.d_model,config.text_config.max_position_embeddings,self.processor.image_seq_length)!=(1024,1024,577):
            raise ValueError('Unexpected Florence-2-large-ft encoder configuration')
        if list(self.model.image_feature_source)!=['spatial_avg_pool','temporal_avg_pool']:
            raise ValueError('Unexpected native Florence visual feature sources')
        if {p.dtype for p in self.model.parameters() if p.is_floating_point()}!={torch.float16}:
            raise ValueError('Retain historical native FP16 parameters')
        self._signature=self._parameters();self._lock=threading.Lock();self.last_fusion_audit=None
    def _parameters(self):
        return tuple((name,id(p),tuple(p.shape),str(p.dtype),str(p.device),p.requires_grad,p._version) for name,p in self.model.named_parameters())
    @torch.inference_mode()
    def __call__(self,image,thermal,phrase,index):
        validate_pair(image,thermal)
        if not self._lock.acquire(blocking=False):raise RuntimeError('Concurrent Florence calls unsupported')
        handles=[];state=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,encoder_calls=0);tensors={}
        try:
            if self._parameters()!=self._signature or self.model.training:raise RuntimeError('Frozen parameter/mode invariant changed')
            prompt=build_prompt(phrase)
            inputs,context=prepare_inputs(self.processor,image,prompt,self.model.config.text_config.max_position_embeddings)
            tinputs,tcontext=prepare_inputs(self.processor,Image.fromarray(thermal),prompt,self.model.config.text_config.max_position_embeddings)
            if context!=tcontext:raise ValueError('RGB/T native text budget differs')
            for key in inputs:
                if key!='pixel_values' and not torch.equal(inputs[key],tinputs[key]):raise ValueError('RGB/T text inputs differ')
            def cast(values):
                return {k:v.to(self.device,dtype=torch.float16) if v.is_floating_point() else v.to(self.device) for k,v in values.items()}
            inputs=cast(inputs);tinputs=cast(tinputs)
            if tuple(inputs['pixel_values'].shape)!=(1,3,768,768):raise ValueError('Expected native 768 square image processing')
            def encoder_check(_module,args,kwargs):
                state['encoder_calls']+=1
                actual=kwargs.get('inputs_embeds')
                if actual is None:raise ValueError('Native encoder did not receive inputs_embeds')
                expected_text=self.model.get_input_embeddings()(inputs['input_ids'])
                expected=torch.cat((tensors['fused_feature'],expected_text),dim=1)
                if not torch.equal(actual,expected):raise RuntimeError('Actual joint encoder input differs from raw visual sum + native text')
                if not torch.equal(actual[:,:577],tensors['rgb_feature']+tensors['thermal_feature']):raise RuntimeError('Joint encoder visual slots are not exact raw sum')
                state['encoder_input_shape']=list(actual.shape);state['exact_raw_sum_consumed']=True;state['native_text_once']=True
                tensors['actual_encoder_input']=actual.detach().clone();tensors['native_text_embeddings']=expected_text.detach().clone()
            encoder=self.model.get_encoder();handles.append(encoder.register_forward_pre_hook(encoder_check,with_kwargs=True))
            with paired_encoding(self.model,tinputs['pixel_values'],state,tensors):
                generated=self.model.generate(**inputs,max_new_tokens=1024,do_sample=False,num_beams=3)
            if (state['rgb_encoder_calls'],state['thermal_encoder_calls'],state['fusion_calls'],state['encoder_calls'])!=(1,1,1,1):
                raise RuntimeError('Native image or joint encoder call count differs')
            if self._parameters()!=self._signature:raise RuntimeError('Parameter versions changed during generation')
            text=self.processor.batch_decode(generated,skip_special_tokens=False)[0]
            parsed=self.processor.post_process_generation(text,task=TASK,image_size=image.size)
            selection=parse_postprocessed(parsed,*image.size,phrase)
            state.update(feature_shape=list(tensors['fused_feature'].shape),feature_sources=list(self.model.image_feature_source),processed_pixel_shape=list(inputs['pixel_values'].shape),dtype=str(tensors['fused_feature'].dtype),device=str(self.device),fusion='A+B after native projection+LayerNorm, before joint encoder',position_policy='each native visual encoding retains its image/temporal positions; complete outputs added',parameters_frozen=True)
            self.last_fusion_audit=state
            audit=os.environ.get('FLORENCE2_RGBT_AUDIT_DIR')
            if audit:
                path=Path(audit);path.mkdir(parents=True,exist_ok=True)
                def cpu(v):return v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v
                payload={k:cpu(v) for k,v in tensors.items()}
                payload.update(rgb_pixel_values=cpu(inputs['pixel_values']),thermal_pixel_values=cpu(tinputs['pixel_values']),input_ids=cpu(inputs['input_ids']),generated_ids=cpu(generated),state=state,phrase=phrase,prompt=prompt,index=index,rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest(),input_context=context,parameter_count=sum(p.numel() for p in self.model.parameters()),trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad))
                torch.save(payload,path/f'{os.getpid()}_{index}_{hashlib.sha256(phrase.encode()).hexdigest()[:12]}.pt')
            return dict(response=text,prompt=prompt,postprocessed=parsed,input_context=context,**selection)
        finally:
            for h in handles:h.remove()
            self._lock.release()
