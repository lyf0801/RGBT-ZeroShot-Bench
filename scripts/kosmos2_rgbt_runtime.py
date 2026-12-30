"""Frozen Kosmos-2: complete vision/latent-query projection twice, raw sum, native LM once."""
from pathlib import Path
import threading,json
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForVision2Seq,AutoProcessor
from evaluate_kosmos2 import select_entity
ROOT=Path(__file__).resolve().parents[1]
PROMPT='<grounding><phrase> {expression}</phrase>'
def phrase(expression):return ' '.join(str(expression).split())
def build_prompt(expression):return PROMPT.format(expression=phrase(expression))
def raw_sum(a,b):
    if (a.shape,a.dtype,a.device)!=(b.shape,b.dtype,b.device):raise ValueError('Paired visual layouts differ')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual features')
    result=a+b
    if not torch.isfinite(result).all():raise ValueError('Nonfinite fusion')
    return result

class Runtime:
    def __init__(self,device='cuda:0'):
        import transformers
        if transformers.__version__!='4.38.2':raise RuntimeError('Keep original Kosmos Transformers4.38.2')
        self.device=torch.device(device);self.cp=ROOT/'checkpoints/kosmos-2'
        model,info=AutoModelForVision2Seq.from_pretrained(str(self.cp),torch_dtype=torch.float32,low_cpu_mem_usage=True,local_files_only=True,output_loading_info=True)
        if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError(info)
        self.model=model.to(self.device).eval().requires_grad_(False)
        self.processor=AutoProcessor.from_pretrained(str(self.cp),local_files_only=True)
        self.loading=info;self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
    def inputs(self,image,expression):
        values=self.processor(text=build_prompt(expression),images=image,return_tensors='pt')
        values={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in values.items()}
        values['pixel_values']=values['pixel_values'].to(torch.float32)
        return values
    def decode(self,output,expression,w,h):
        raw=self.processor.batch_decode(output,skip_special_tokens=False)[0]
        text,entities=self.processor.post_process_generation(raw)
        box=select_entity(entities,phrase(expression))
        pred=None if box is None else [box[0]*w,box[1]*h,box[2]*w,box[3]*h]
        return dict(prompt=build_prompt(expression),input_phrase=phrase(expression),response=raw,parsed_text=text,entities=json.loads(json.dumps(entities)),pred_xyxy=pred,response_token_ids=output[0].cpu().tolist())
    @torch.inference_mode()
    def native(self,image,expression):
        values=self.inputs(image,expression)
        output=self.model.generate(**values,max_new_tokens=128,do_sample=False,use_cache=True)
        return self.decode(output,expression,*image.size)
    def encode(self,pixels):
        outputs=self.model.vision_model(pixels)
        normalized=torch.nn.functional.normalize(self.model.vision_model.model.post_layernorm(outputs[0]),dim=-1)
        projected,_=self.model.image_to_text_projection(normalized)
        return projected,normalized
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        with Image.open(rgb_path) as source:image=source.convert('RGB')
        w,h=image.size
        if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original first-channel repeat3 thermal required')
        if not self.lock.acquire(False):raise RuntimeError('Concurrent/reentrant request forbidden')
        language=self.model.text_model.model
        original=language.forward_embedding;had='forward_embedding' in language.__dict__;saved=language.__dict__.get('forward_embedding')
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            a=self.inputs(image,expression);b=self.inputs(Image.fromarray(thermal),expression)
            if set(a)!=set(b) or any(not torch.equal(a[k],b[k]) for k in set(a)-{'pixel_values'}):raise ValueError('Native paired text/layout differs')
            if a['pixel_values'].shape!=b['pixel_values'].shape or a['pixel_values'].shape!=(1,3,224,224):raise ValueError('Native224 layout differs')
            rgb,rgb_norm=self.encode(a['pixel_values']);tir,tir_norm=self.encode(b['pixel_values']);fused=raw_sum(rgb,tir)
            audit=dict(rgb_encoder_calls=1,thermal_encoder_calls=1,rgb_projector_calls=1,thermal_projector_calls=1,fusion_calls=1,language_prefill_calls=0,raw_sum_exact=torch.equal(fused,rgb+tir),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),native_pixel_shape=list(a['pixel_values'].shape))
            def embedding(*args,**kwargs):
                features=kwargs.get('image_embeds')
                if features is None:return original(*args,**kwargs)
                audit['language_prefill_calls']+=1
                mask=kwargs['img_input_mask'].bool();ids=kwargs['input_ids']
                expected=language.embed_tokens(ids).clone();native_text=expected[~mask].clone()
                expected[mask]=fused.view(-1,fused.shape[-1])
                audit.update(actual_language_features_exact=torch.equal(features,fused),native_input_ids_exact=torch.equal(ids,a['input_ids']),native_image_mask_exact=torch.equal(mask,a['image_embeds_position_mask'].bool()),nonimage_embeddings_native=torch.equal(expected[~mask],native_text))
                positions=language.embed_positions(input_ids=ids,inputs_embeds=expected,past_key_values_length=kwargs.get('past_key_values_length',0),position_ids=kwargs.get('position_ids')).to(expected.device)
                expected=expected*language.embed_scale+positions
                hidden=original(*args,**kwargs)
                audit['actual_embedding_positions_exact']=torch.equal(hidden,expected)
                if not all(audit[k] for k in ['actual_language_features_exact','native_input_ids_exact','native_image_mask_exact','nonimage_embeddings_native','actual_embedding_positions_exact']):raise ValueError('Native language fusion/positions mismatch')
                if self.capture:self.captured['actual_language_embedding']=hidden.clone()
                return hidden
            if self.capture:self.captured=dict(inputs=a,thermal_inputs=b,rgb_projected=rgb.clone(),thermal_projected=tir.clone(),fused=fused.clone(),rgb_normalized=rgb_norm.clone(),thermal_normalized=tir_norm.clone())
            language.forward_embedding=embedding
            output=self.model.generate(**a,image_embeds=fused,max_new_tokens=128,do_sample=False,use_cache=True)
            if audit['language_prefill_calls']!=1:raise ValueError('Expected exactly one native language prefill')
            self.last_fusion_audit=audit
            return dict(**self.decode(output,expression,w,h),fusion_audit=audit)
        finally:
            if had:language.forward_embedding=saved
            else:delattr(language,'forward_embedding')
            self.lock.release()
