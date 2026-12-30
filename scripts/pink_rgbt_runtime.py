"""Frozen original Pink CLIP+adapters+projection raw RGB+T before native Llama."""
from pathlib import Path
import threading
from contextlib import contextmanager
import numpy as np
from PIL import Image
import torch
from pink_protocol import build_prompts,parse_response
ROOT=Path(__file__).resolve().parents[1]
@contextmanager
def scoped(obj,name,replacement):
    had=name in obj.__dict__;old=obj.__dict__.get(name);setattr(obj,name,replacement)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)
def raw_sum(a,b):
    if not a.is_floating_point() or not b.is_floating_point() or a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired continuous feature layout/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw visual sum')
    return out
class Runtime:
    def __init__(self,device,output):
        import json,transformers
        from pink_runtime import load_model
        self.device=str(device);torch.cuda.set_device(torch.device(device));torch.set_num_threads(4);torch.manual_seed(0)
        self.tokenizer,self.model,self.transform=load_model(ROOT/'checkpoints/pink-refcoco',ROOT/'checkpoints/llama2-7b-chat',device,Path(output))
        self.model.eval().requires_grad_(False);self.loading=json.loads((Path(output)/'model_runtime.json').read_text())
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved native model weights')
        if self.model.config.clip_select_layer!=-2 or self.model.config.num_patches!=256:raise ValueError('Native selected layer/patches differ')
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
    def inputs(self,image,prompt):
        pixels=self.transform(image).unsqueeze(0).to(self.device)
        ids=self.tokenizer([prompt],return_tensors='pt',padding='longest',max_length=self.tokenizer.model_max_length,truncation=True).to(self.device)
        if pixels.shape!=(1,3,224,224):raise ValueError('Author native224 preprocessing differs')
        return pixels,ids
    def generate(self,pixels,encoded,w,h):
        out=self.model.generate(encoded.input_ids,images=pixels,has_images=[True],attention_mask=encoded.attention_mask,do_sample=False,num_beams=1,temperature=0.7,max_new_tokens=1024)
        ids=out[:,encoded.input_ids.shape[1]:]
        response=self.tokenizer.batch_decode(ids,skip_special_tokens=True)[0].strip()
        return dict(response=response,response_token_ids=ids[0].cpu().tolist(),**parse_response(response,w,h))
    @torch.inference_mode()
    def native(self,path,prompt):
        with Image.open(path) as source:image=source.convert('RGB')
        pixels,encoded=self.inputs(image,prompt)
        return self.generate(pixels,encoded,*image.size)
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression,prompt):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent/reentrant Pink request forbidden')
        handles=[]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired uint8 repeat3 T required')
            a,encoded=self.inputs(image,prompt);b,te=self.inputs(Image.fromarray(thermal),prompt)
            if any(not torch.equal(encoded[k],te[k]) for k in encoded):raise ValueError('Paired native tokenization differs')
            model=self.model;native=model.encode_image;state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0,first_decoder_prefill_calls=0)
            visual=encoded.input_ids==model.config.im_patch_token
            positions=encoded.attention_mask.long().cumsum(-1)-1;positions.masked_fill_(encoded.attention_mask==0,1)
            def encode(images):
                if audit['fusion_calls'] or not torch.equal(images,a):raise ValueError('Unexpected/repeated native visual prefill')
                af=native(images);bf=native(b);fused=raw_sum(af,bf)
                if fused.shape!=(1,256,4096):raise ValueError('Native visual projection layout differs')
                state['fused']=fused
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,af+bf),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),language_dtype=str(model.get_input_embeddings().weight.dtype))
                if self.capture:state.update(rgb_features=af.clone(),thermal_features=bf.clone())
                return fused
            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]==1:return
                expected=model.get_input_embeddings()(encoded.input_ids);expected[visual]=state['fused'].to(expected.dtype).reshape(-1,4096)
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,actual_language_inputs_exact=torch.equal(hidden,expected),nonimage_slots_native=torch.equal(hidden[~visual],expected[~visual]),native_positions_equal=torch.equal(kwargs['position_ids'],positions),native_attention_mask_equal=torch.equal(kwargs['attention_mask'],encoded.attention_mask))
                if not all(audit[k] for k in ['actual_language_inputs_exact','nonimage_slots_native','native_positions_equal','native_attention_mask_equal']):raise ValueError('Actual native Llama image/text/positions/mask differs')
                state['expected']=expected
                if self.capture:state.update(language_input=hidden.clone(),position_ids=kwargs['position_ids'].clone(),attention_mask=kwargs['attention_mask'].clone())
            def decoder(module,args,kwargs):
                hidden=args[0] if args else kwargs['hidden_states']
                if hidden.shape[1]==1:return
                audit.update(first_decoder_prefill_calls=audit['first_decoder_prefill_calls']+1,actual_first_decoder_inputs_exact=torch.equal(hidden,state['expected']),actual_first_decoder_positions_exact=torch.equal(kwargs['position_ids'],positions))
                if not audit['actual_first_decoder_inputs_exact'] or not audit['actual_first_decoder_positions_exact']:raise ValueError('Actual first Llama layer differs')
                if self.capture:state.update(causal_mask=None if kwargs.get('attention_mask') is None else kwargs['attention_mask'].clone())
            handles.append(model.model.register_forward_pre_hook(language,with_kwargs=True));handles.append(model.model.layers[0].register_forward_pre_hook(decoder,with_kwargs=True))
            with scoped(model,'encode_image',encode):result=self.generate(a,encoded,w,h)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls','first_decoder_prefill_calls']):raise ValueError('Fusion/native consumer counts differ')
            if self.capture:state.update(rgb_pixels=a.clone(),thermal_pixels=b.clone(),input_ids=encoded.input_ids.clone());self.captured=state
            self.last_fusion_audit=audit
            return dict(**result,width=w,height=h,input_phrase=expression,task_prompt=prompt,prompt=prompt,input_tokens=int(encoded.input_ids.shape[1]),output_tokens=len(result['response_token_ids']),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            self.lock.release()
