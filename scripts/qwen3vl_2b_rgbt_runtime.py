"""Retained aligned Qwen3-VL REC with frozen full visual/merger RGB+T raw sum."""
from pathlib import Path
import threading,random
from functools import lru_cache
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from evaluate_qwen import processor_inputs,messages_for
from qwen_rec_io import TASK_PROMPT,decode_single_box
ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT=ROOT/'checkpoints/qwen3-vl-2b-instruct'
def build_prompt(expression):return TASK_PROMPT.format(ref_sentence=expression)
@lru_cache(maxsize=1)
def native_processor():return AutoProcessor.from_pretrained(CHECKPOINT,local_files_only=True,use_fast=False)
def chat_prompt(expression):return native_processor().apply_chat_template(messages_for('UNUSED',expression),tokenize=False,add_generation_prompt=True)
def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Native tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired native feature layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid native visual features')
    result=a+b
    if not torch.isfinite(result).all():raise ValueError('Nonfinite raw visual sum')
    return result
class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=torch.device(device);torch.cuda.set_device(self.device);torch.set_num_threads(4)
        random.seed(1234);torch.manual_seed(1234);torch.cuda.manual_seed_all(1234)
        self.processor=native_processor()
        self.model,self.loading=Qwen3VLForConditionalGeneration.from_pretrained(CHECKPOINT,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':str(self.device)},local_files_only=True,output_loading_info=True)
        if any(self.loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError('Strict native checkpoint loading failed: '+str(self.loading))
        self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved native parameters')
        core=self.model.model
        if self.model.config._attn_implementation!='sdpa' or core.visual.config._attn_implementation!='sdpa' or core.language_model.config._attn_implementation!='sdpa':raise ValueError('Retained original SDPA required for both branches')
        if len(core.visual.blocks)!=24 or core.visual.spatial_merge_size!=2 or core.config.vision_config.patch_size!=16:raise ValueError('Pinned native visual layout differs')
        if core.visual.deepstack_visual_indexes!=[5,11,17]:raise ValueError('Pinned DeepStack levels differ')
        self.lock=threading.Lock();self.capture=False;self.captured=None;self.last_fusion_audit={}
    def inputs(self,image,expression):
        inputs,prompt=processor_inputs(self.processor,image,expression)
        if 'pixel_values_videos' in inputs:raise ValueError('Static single-image REC only')
        return inputs.to(self.device),prompt
    def generate(self,inputs,w,h):
        output=self.model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=256,use_cache=True)
        ids=output[:,inputs.input_ids.shape[1]:]
        response=self.processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        parsed=decode_single_box(response,w,h,'normalized_0_1000_original_image')
        truncated=ids.shape[1]>=256
        if truncated:parsed.update(pred_xyxy=None,parse_error='generation_length_limit')
        return dict(response=response,response_token_ids=ids[0].cpu().tolist(),output_tokens=int(ids.shape[1]),truncated=truncated,**parsed)
    @torch.inference_mode()
    def native(self,image,expression):
        inputs,_=self.inputs(image,expression)
        return self.generate(inputs,*image.size)
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent/reentrant RGB-T request forbidden')
        handles=[];core=self.model.model;lm=core.language_model;native=core.get_image_features;native_deep=lm._deepstack_process
        saved=[(obj,name,name in obj.__dict__,obj.__dict__.get(name)) for obj,name in [(core,'get_image_features'),(lm,'_deepstack_process')]]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Paired geometry/stored uint8 repeated thermal required')
            a,prompt=self.inputs(image,expression);b,tp=self.inputs(Image.fromarray(thermal),expression)
            if prompt!=tp or set(a)!=set(b):raise ValueError('Native paired prompt/fields differ')
            for key in set(a)-{'pixel_values'}:
                if not torch.equal(a[key],b[key]):raise ValueError('Native paired tokens/grid differ '+key)
            pos,_=core.get_rope_index(a.input_ids,a.image_grid_thw,None,attention_mask=a.attention_mask)
            textpos=(a.attention_mask.long().cumsum(-1)-1).masked_fill(a.attention_mask==0,1)
            fullpos=pos
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0,first_decoder_prefill_calls=0,deepstack_calls=0)
            def features(pixel_values,image_grid_thw=None):
                if audit['fusion_calls'] or not torch.equal(pixel_values,a.pixel_values) or not torch.equal(image_grid_thw,a.image_grid_thw):raise ValueError('Unexpected native visual prefill')
                af,ad=native(pixel_values,image_grid_thw);bf,bd=native(b.pixel_values,b.image_grid_thw)
                if len(af)!=1 or len(bf)!=1 or len(ad)!=3 or len(bd)!=3:raise ValueError('Exactly one native image expected')
                value=raw_sum(af[0],bf[0]);state['fused']=value;state['deep']=[raw_sum(x,y) for x,y in zip(ad,bd)]
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(value,af[0]+bf[0]),feature_shape=list(value.shape),feature_dtype=str(value.dtype),vision_blocks=24,single_image_grid=image_grid_thw.tolist(),deepstack_visual_indexes=[5,11,17],deepstack_shapes=[list(x.shape) for x in state['deep']],all_deepstack_raw_sum_exact=all(torch.equal(z,x+y) for x,y,z in zip(ad,bd,state['deep'])))
                if self.capture:state.update(rgb_features=af[0].clone(),thermal_features=bf[0].clone(),rgb_deep=[x.clone() for x in ad],thermal_deep=[x.clone() for x in bd])
                return (value,),state['deep']
            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]!=a.input_ids.shape[1]:return
                mask=a.input_ids==self.model.config.image_token_id
                expected=self.model.get_input_embeddings()(a.input_ids).clone();expected[mask]=state['fused'].to(expected.dtype)
                actualpos=kwargs['position_ids']
                if not torch.equal(kwargs['visual_pos_masks'],mask) or len(kwargs['deepstack_visual_embeds'])!=3 or not all(torch.equal(x,y) for x,y in zip(kwargs['deepstack_visual_embeds'],state['deep'])):raise ValueError('Actual native visual mask/DeepStack bundle differs')
                if not torch.equal(hidden,expected) or not torch.equal(actualpos,fullpos) or not torch.equal(kwargs['attention_mask'],a.attention_mask):raise ValueError('Actual native language image/text/mRoPE/mask differs')
                if kwargs.get('past_key_values') is not None and int(kwargs['past_key_values'].get_seq_length())!=0:raise ValueError('Original empty native prefill cache required')
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,actual_language_inputs_exact=True,nonimage_slots_native=True,native_mrope_positions_exact=True,native_attention_mask_exact=True,deepstack_language_bundle_exact=True,prefill_tokens=int(a.input_ids.shape[1]),cache_initial_length=0)
                state['expected']=expected
                if self.capture:state.update(language_input=hidden.clone(),position_ids=actualpos.clone(),attention_mask=kwargs['attention_mask'].clone(),cache_position=kwargs['cache_position'].clone())
            def decoder(module,args,kwargs):
                hidden=args[0] if args else kwargs.get('hidden_states')
                if hidden is None or hidden.shape[1]!=a.input_ids.shape[1]:return
                if not torch.equal(hidden,state['expected']) or kwargs['past_key_values'].get_seq_length()!=0:raise ValueError('Actual first decoder/prefill cache differs')
                audit.update(first_decoder_prefill_calls=audit['first_decoder_prefill_calls']+1,actual_first_decoder_inputs_exact=True)
                if self.capture:state.update(decoder_hidden=hidden.clone(),decoder_position_ids=kwargs['position_ids'].clone() if kwargs['position_ids'] is not None else None,decoder_mask=kwargs['attention_mask'].clone() if torch.is_tensor(kwargs['attention_mask']) else kwargs['attention_mask'],decoder_rope=tuple(x.clone() for x in kwargs['position_embeddings']))
            def deepstack(hidden,visual_pos_masks,visual_embeds):
                i=audit['deepstack_calls']
                if i>=3 or not torch.equal(visual_embeds,state['deep'][i]):raise ValueError('Actual DeepStack injection differs')
                before=hidden.clone();result=native_deep(hidden,visual_pos_masks,visual_embeds)
                exact=torch.equal(result[visual_pos_masks],before[visual_pos_masks]+state['deep'][i]);text=torch.equal(result[~visual_pos_masks],before[~visual_pos_masks])
                if not exact or not text:raise ValueError('Native DeepStack residual update differs')
                audit['deepstack_calls']+=1;audit.setdefault('deepstack_actual_updates_exact',[]).append(exact);audit.setdefault('deepstack_nonvisual_slots_unchanged',[]).append(text)
                if self.capture:state.setdefault('deepstack_updates',[]).append((before,result.clone(),visual_pos_masks.clone()))
                return result
            core.get_image_features=features;lm._deepstack_process=deepstack;handles.append(lm.register_forward_pre_hook(language,with_kwargs=True));handles.append(lm.layers[0].register_forward_pre_hook(decoder,with_kwargs=True))
            result=self.generate(a,w,h)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls','first_decoder_prefill_calls']):raise ValueError('Unexpected native fusion/prefill count '+str(audit))
            if audit['deepstack_calls']!=3:raise ValueError('Exactly three native DeepStack injections required')
            if self.capture:state.update(inputs=a,thermal_inputs=b);self.captured=state
            self.last_fusion_audit=audit
            geometry=dict(model_input_width=int(a.image_grid_thw[0,2])*16,model_input_height=int(a.image_grid_thw[0,1])*16,original_size=[w,h],image_grid_thw=a.image_grid_thw.tolist(),pixel_values_shape=list(a.pixel_values.shape),input_tokens=int(a.input_ids.shape[-1]))
            return dict(**result,width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),prompt=build_prompt(expression),actual_chat_prompt=prompt,input_geometry=geometry,image_grid_thw=a.image_grid_thw.tolist(),input_tokens=int(a.input_ids.shape[1]),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            for obj,name,had,value in saved:
                if had:setattr(obj,name,value)
                else:obj.__dict__.pop(name,None)
            self.lock.release()
