"""Frozen native Photon complete global/local projection rawA+B, then native detect."""
import hashlib,threading
from contextlib import contextmanager,ExitStack
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from moondream31_runtime_zenith import Runtime as NativeRuntime,parse_response,sample_seed,verify,CONFIG
ROOT=Path(__file__).resolve().parents[1]
def build_prompt(expression):return expression
@contextmanager
def scoped(obj,name,value):
    present=name in obj.__dict__;old=obj.__dict__.get(name);setattr(obj,name,value)
    try:yield
    finally:
        if present:setattr(obj,name,old)
        else:delattr(obj,name)
def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired feature layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw sum')
    return out
class Runtime(NativeRuntime):
    def __init__(self,device='cuda:0'):
        torch.set_num_threads(4)
        # Use the author's supported cache switch: each expression encodes both images.
        import moondream31_runtime_zenith as original
        config=dict(CONFIG,runtime_overrides=dict(CONFIG['runtime_overrides'],enable_prefix_cache=False))
        with scoped(original,'CONFIG',config):super().__init__(ROOT/'checkpoints/moondream3.1-9b-a2b',device)
        self.native_runtime=self.model._engine.runtime
        self.native_runtime.model.eval().requires_grad_(False);self.native_runtime.region.eval().requires_grad_(False)
        if any(p.is_meta for module in [self.native_runtime.model,self.native_runtime.region] for p in module.parameters()):raise ValueError('Unresolved native checkpoint parameters')
        self.lock=threading.Lock();self.capture=False;self.captured=None;self.last_fusion_audit={};self.calls=0
    def native(self,image,expression,seed):
        torch.manual_seed(seed)
        response=self.model.detect(image,expression)
        torch.cuda.synchronize(self.device)
        return dict(response=response,prompt=expression,seed=seed,original_size=list(image.size),**parse_response(response,*image.size))
    def __call__(self,rgb_path,thermal,expression,seed):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent Photon RGB-T invocation forbidden')
        try:
            from moondream.photon_client import _image_to_bytes
            with Image.open(rgb_path) as opened:image=opened.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired uint8 repeated3 T required')
            rgb_bytes=_image_to_bytes(image);t_bytes=_image_to_bytes(Image.fromarray(thermal))
            rt=self.native_runtime
            # Both use precisely the original SDK JPEG95 -> native overlap preprocessor.
            rgb_overlap=rt.preprocess_image_async(rgb_bytes).result();t_overlap=rt.preprocess_image_async(t_bytes).result()
            if rgb_overlap['tiling']!=t_overlap['tiling'] or rgb_overlap['crops'].shape!=t_overlap['crops'].shape:raise ValueError('Native paired crops/tiling differ')
            if rt.prefix_cache is not None:raise ValueError('RGB-T requires full dual-image prefill, not native single-image prefix memoization')
            audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,language_prefill_calls=0);state={}
            native_encode=rt.encode_image;native_embed=rt._embed_tokens;native_full=rt._prepare_full_prefill_inputs;native_prefill=rt._prefill_impl
            def encode(source,*,overlap=None):
                if audit['rgb_encoder_calls'] or overlap is None or overlap['tiling']!=rgb_overlap['tiling'] or not np.array_equal(overlap['crops'],rgb_overlap['crops']):raise ValueError('Unexpected native RGB image/crop invocation')
                a=native_encode(source,overlap=overlap).clone()
                b=native_encode(None,overlap=t_overlap).clone()
                value=raw_sum(a,b)
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,raw_sum_exact=torch.equal(value,a+b),feature_shape=list(value.shape),crop_count=len(overlap['crops']),tiling=list(overlap['tiling']))
                state['fused']=value
                if self.capture:state.update(rgb_features=a,thermal_features=b,rgb_overlap=overlap,thermal_overlap=t_overlap,rgb_jpeg=rgb_bytes,thermal_jpeg=t_bytes)
                return value
            def embed(tokens,**kwargs):
                value=native_embed(tokens,**kwargs)
                state['text']=value.clone();state['tokens']=list(tokens)
                return value
            def full(tokens_list,images,image_crops,prompt_len,**kwargs):
                value,pos,blocks=native_full(tokens_list,images,image_crops,prompt_len,**kwargs)
                text=state['text'];fused=state['fused'];expected=torch.cat([text[:,:1,:],fused.unsqueeze(0),text[:,1:,:]],dim=1)
                expected_blocks=torch.tensor([0]*(fused.shape[0]+1)+[-1]*(text.shape[1]-1),dtype=torch.int32,device=self.device)
                if pos!=0 or not torch.equal(value,expected) or not torch.equal(blocks,expected_blocks):raise ValueError('Native image/BOS/text interleave or bidirectional mask changed')
                state.update(expected=expected,blocks=expected_blocks)
                return value,pos,blocks
            def prefill(inputs_embeds,attn_mask,position_ids,*args,**kwargs):
                if audit['language_prefill_calls'] or not torch.equal(inputs_embeds,state['expected']):raise ValueError('Actual native text decoder received wrong image/text features')
                if attn_mask is not None or not kwargs['use_prefix_attn'] or not torch.equal(kwargs['block_sequence_ids'],state['blocks'][None,:]):raise ValueError('Native attention contract changed')
                if not torch.equal(position_ids,torch.arange(inputs_embeds.shape[1],device=inputs_embeds.device)[None,:]):raise ValueError('Native positions changed')
                audit.update(language_prefill_calls=1,actual_language_inputs_exact=True,native_image_block_mask_exact=True,native_positions_exact=True,native_prefix_memoization_disabled=True)
                if self.capture:state.update(language_input=inputs_embeds.clone(),position_ids=position_ids.clone(),block_sequence_ids=kwargs['block_sequence_ids'].clone())
                return native_prefill(inputs_embeds,attn_mask,position_ids,*args,**kwargs)
            torch.manual_seed(seed)
            with ExitStack() as stack:
                for name,value in [('encode_image',encode),('_embed_tokens',embed),('_prepare_full_prefill_inputs',full),('_prefill_impl',prefill)]:stack.enter_context(scoped(rt,name,value))
                response=self.model.detect(image,expression)
                torch.cuda.synchronize(self.device)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls']):raise ValueError('Native dual encode/prefill calls differ: '+str(audit))
            self.last_fusion_audit=audit
            if self.capture:self.captured=state
            return dict(response=response,**parse_response(response,w,h),width=w,height=h,input_phrase=expression,task_prompt=expression,prompt=expression,seed=seed,original_size=[w,h],fusion_audit=audit)
        finally:self.lock.release()
