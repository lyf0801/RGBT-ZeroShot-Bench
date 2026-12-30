"""Retained aligned Qwen3.8 REC with frozen full visual/merger RGB+T raw sum."""
from pathlib import Path
import threading,random
from functools import lru_cache
import numpy as np
from PIL import Image
import torch
from qwen35_rec_adapter import load_processor,load_model,processor_inputs,CHAT_TEMPLATE_KWARGS
from evaluate_qwen import messages_for

from qwen_rec_io import TASK_PROMPT,decode_single_box
ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT=ROOT/'checkpoints/qwen3.8-27b'
def build_prompt(expression):return TASK_PROMPT.format(ref_sentence=expression)
@lru_cache(maxsize=1)
def native_processor():return load_processor(CHECKPOINT)
def chat_prompt(expression):return native_processor().apply_chat_template(messages_for('UNUSED',expression),tokenize=False,add_generation_prompt=True,**CHAT_TEMPLATE_KWARGS)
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
        if self.processor.image_processor.patch_size!=16:raise ValueError('Pinned native patch16 processor required')
        self.model,self.loading=load_model(CHECKPOINT,self.device)
        if any(self.loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError('Strict native checkpoint loading failed: '+str(self.loading))
        self.model.eval().requires_grad_(False)
        if list(self.model._keys_to_ignore_on_load_unexpected or [])!=[r'^mtp.*']:raise ValueError('Only native MTP ignored-key pattern allowed')
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved native parameters')
        core=self.model.model
        if self.model.config._attn_implementation!='sdpa' or core.visual.config._attn_implementation!='sdpa' or core.language_model.config._attn_implementation!='sdpa':raise ValueError('Retained original SDPA required for both branches')
        if len(core.visual.blocks)!=27 or core.visual.spatial_merge_size!=2 or core.config.vision_config.patch_size!=16:raise ValueError('Pinned native visual layout differs')
        if core.config.vision_config.deepstack_visual_indexes or core.language_model.config.layer_types!=(['linear_attention']*3+['full_attention'])*16:raise ValueError('Pinned hybrid attention layout differs')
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
        handles=[];core=self.model.model;lm=core.language_model;native=core.get_image_features
        present='get_image_features' in core.__dict__;saved=core.__dict__.get('get_image_features')
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Paired geometry/stored uint8 repeated thermal required')
            a,prompt=self.inputs(image,expression);b,tp=self.inputs(Image.fromarray(thermal),expression)
            if prompt!=tp or set(a)!=set(b):raise ValueError('Native paired prompt/fields differ')
            for key in set(a)-{'pixel_values'}:
                if not torch.equal(a[key],b[key]):raise ValueError('Native paired tokens/grid differ '+key)
            pos,_=core.get_rope_index(a.input_ids,a.mm_token_type_ids,image_grid_thw=a.image_grid_thw,attention_mask=a.attention_mask)
            textpos=(a.attention_mask.long().cumsum(-1)-1).masked_fill(a.attention_mask==0,1)
            fullpos=torch.cat([textpos[None],pos],dim=0)
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0,first_decoder_prefill_calls=0,first_full_attention_prefill_calls=0)
            def features(pixel_values,image_grid_thw=None,**kwargs):
                if audit['fusion_calls'] or not torch.equal(pixel_values,a.pixel_values) or not torch.equal(image_grid_thw,a.image_grid_thw):raise ValueError('Unexpected native visual prefill')
                ao=native(pixel_values,image_grid_thw,**kwargs);bo=native(b.pixel_values,b.image_grid_thw,**kwargs);af=ao.pooler_output;bf=bo.pooler_output
                if len(af)!=1 or len(bf)!=1:raise ValueError('Exactly one native image expected')
                value=raw_sum(af[0],bf[0]);state['fused']=value
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(value,af[0]+bf[0]),feature_shape=list(value.shape),feature_dtype=str(value.dtype),vision_blocks=27,hybrid_language_layers=64,linear_attention_layers=48,full_attention_layers=16,single_image_grid=image_grid_thw.tolist())
                if self.capture:state.update(rgb_features=af[0].clone(),thermal_features=bf[0].clone())
                ao.pooler_output=(value,);return ao
            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]!=a.input_ids.shape[1]:return
                mask=a.input_ids==self.model.config.image_token_id
                expected=self.model.get_input_embeddings()(a.input_ids).clone();expected[mask]=state['fused'].to(expected.dtype)
                actualpos=kwargs['position_ids']
                if not torch.equal(hidden,expected) or not torch.equal(actualpos,fullpos) or not torch.equal(kwargs['attention_mask'],a.attention_mask):raise ValueError('Actual native language image/text/mRoPE/mask differs')
                if not kwargs.get('use_cache') or int(kwargs['past_key_values'].get_seq_length())!=0 or kwargs['past_key_values'].has_previous_state():raise ValueError('Original empty native prefill cache required')
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,actual_language_inputs_exact=True,nonimage_slots_native=True,native_mrope_positions_exact=True,native_attention_mask_exact=True,prefill_tokens=int(a.input_ids.shape[1]),cache_initial_length=0)
                state['expected']=expected
                if self.capture:state.update(language_input=hidden.clone(),position_ids=actualpos.clone(),attention_mask=kwargs['attention_mask'].clone(),cache_layer_types=[type(x).__name__ for x in kwargs['past_key_values'].layers])
            def decoder(module,args,kwargs):
                hidden=args[0] if args else kwargs.get('hidden_states')
                if hidden is None or hidden.shape[1]!=a.input_ids.shape[1]:return
                if not torch.equal(hidden,state['expected']) or not kwargs.get('use_cache') or kwargs['past_key_values'].get_seq_length()!=0 or kwargs['past_key_values'].has_previous_state(0):raise ValueError('Actual first decoder/prefill cache differs')
                audit.update(first_decoder_prefill_calls=audit['first_decoder_prefill_calls']+1,actual_first_decoder_inputs_exact=True)
                if self.capture:state.update(decoder_hidden=hidden.clone(),decoder_position_ids=kwargs['position_ids'].clone() if kwargs['position_ids'] is not None else None,decoder_mask=kwargs['attention_mask'].clone() if torch.is_tensor(kwargs['attention_mask']) else kwargs['attention_mask'],decoder_rope=tuple(x.clone() for x in kwargs['position_embeddings']))
            def full_attention(module,args,kwargs):
                hidden=args[0] if args else kwargs.get('hidden_states')
                if hidden is None or hidden.shape[1]!=a.input_ids.shape[1]:return
                if kwargs['past_key_values'].get_seq_length()!=0 or not all(kwargs['past_key_values'].has_previous_state(i) for i in [0,1,2]):raise ValueError('Native hybrid prefill cache ordering differs')
                audit.update(first_full_attention_prefill_calls=audit['first_full_attention_prefill_calls']+1,native_hybrid_cache_order_exact=True)
                if self.capture:state.update(full_hidden=hidden.clone(),full_mask=kwargs['attention_mask'].clone() if torch.is_tensor(kwargs['attention_mask']) else kwargs['attention_mask'],full_position_ids=kwargs['position_ids'].clone() if kwargs['position_ids'] is not None else None,full_rope=tuple(x.clone() for x in kwargs['position_embeddings']))
            core.get_image_features=features;handles.append(lm.register_forward_pre_hook(language,with_kwargs=True));handles.append(lm.layers[0].register_forward_pre_hook(decoder,with_kwargs=True));handles.append(lm.layers[3].register_forward_pre_hook(full_attention,with_kwargs=True))
            result=self.generate(a,w,h)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls','first_decoder_prefill_calls','first_full_attention_prefill_calls']):raise ValueError('Unexpected native fusion/prefill count '+str(audit))
            if self.capture:state.update(inputs=a,thermal_inputs=b);self.captured=state
            self.last_fusion_audit=audit
            geometry=dict(model_input_width=int(a.image_grid_thw[0,2])*16,model_input_height=int(a.image_grid_thw[0,1])*16,original_size=[w,h],image_grid_thw=a.image_grid_thw.tolist(),pixel_values_shape=list(a.pixel_values.shape),input_tokens=int(a.input_ids.shape[-1]))
            return dict(**result,width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),prompt=build_prompt(expression),actual_chat_prompt=prompt,input_geometry=geometry,image_grid_thw=a.image_grid_thw.tolist(),input_tokens=int(a.input_ids.shape[1]),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            if present:core.get_image_features=saved
            else:core.__dict__.pop('get_image_features',None)
            self.lock.release()
