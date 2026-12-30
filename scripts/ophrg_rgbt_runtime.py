"""OP-HRG: same frozen author checkpoint, raw final AND all DeepStack RGB+T features."""
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import random
ROOT=Path(__file__).resolve().parents[1]
from evaluate_ophrg_thermal_zenith import decode_boxes
PROMPT=(ROOT/'vendor/op-hrg_zenith/training/prompts/ophrg_prompt.txt').read_text()
def prepare_phrase(expression):return ' '.join(str(expression).split()).lower().strip('.')
def build_prompt(expression):return PROMPT.format(Question=prepare_phrase(expression))

def raw_sum(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
        raise ValueError('RGB/T native feature layout/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Nonfinite native visual features')
    result=a+b
    if not torch.isfinite(result).all():raise ValueError('Nonfinite raw visual sum')
    return result

class Runtime:
    def __init__(self,device='cuda:0'):
        import transformers
        if transformers.__version__!='4.57.1':
            raise RuntimeError('Use the current original OP-HRG dependency view (transformers4.57.1)')
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        self.device=torch.device(device);torch.cuda.set_device(self.device);torch.set_num_threads(4);torch.manual_seed(1234)
        self.processor=AutoProcessor.from_pretrained(ROOT/'checkpoints/ophrg-qwen3vl4b',local_files_only=True,padding_side='left')
        self.processor.tokenizer.padding_side='left'
        model,info=Qwen3VLForConditionalGeneration.from_pretrained(ROOT/'checkpoints/ophrg-qwen3vl4b',dtype=torch.bfloat16,device_map={'':str(self.device)},local_files_only=True,attn_implementation='flash_attention_2',output_loading_info=True)
        if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError('Native strict loading failed: '+str(info))
        self.model=model.eval().requires_grad_(False);self.loading=info
        if any(p.is_meta for p in self.model.parameters()):raise RuntimeError('Unresolved native weights')
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
        if self.model.config.vision_config.deepstack_visual_indexes!=[5,11,17]:raise ValueError('Pinned native DeepStack levels differ')
        if self.model.config._attn_implementation!='flash_attention_2':raise ValueError('Native FlashAttention2 required')

    def inputs(self,image,expression):
        query=build_prompt(expression)
        messages=[dict(role='user',content=[dict(type='image',image=image.resize((1024,1024),Image.Resampling.BILINEAR)),dict(type='text',text=query)])]
        inputs=self.processor.apply_chat_template(messages,tokenize=True,padding=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(self.device)
        rendered=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        return query,rendered,inputs

    def generate(self,inputs,w,h):
        output=self.model.generate(**inputs,do_sample=False,max_new_tokens=2048,use_cache=True)
        ids=output[:,inputs.input_ids.shape[1]:]
        response=self.processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        prediction,error=decode_boxes(response,w,h,'')
        return dict(response=response,response_token_ids=ids[0].cpu().tolist(),pred_xyxy=prediction,parse_error=error)

    @torch.inference_mode()
    def native(self,path,expression):
        with Image.open(path) as source:image=source.convert('RGB')
        _,_,inputs=self.inputs(image,expression)
        return self.generate(inputs,*image.size)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        with Image.open(rgb_path) as source:image=source.convert('RGB')
        w,h=image.size
        if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):
            raise ValueError('Original paired geometry / repeated thermal channel differs')
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent/reentrant OP-HRG request forbidden')
        core=self.model.model;lm=core.language_model;native=core.get_image_features;native_deep=lm._deepstack_process
        saved=[(obj,name,name in obj.__dict__,obj.__dict__.get(name)) for obj,name in [(core,'get_image_features'),(lm,'_deepstack_process')]]
        handles=[]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            query,prompt,a=self.inputs(image,expression);tquery,tprompt,b=self.inputs(Image.fromarray(thermal),expression)
            if query!=tquery or prompt!=tprompt or set(a)!=set(b):raise ValueError('Native paired chat differs')
            for key in set(a)-{'pixel_values'}:
                if not torch.equal(a[key],b[key]):raise ValueError('Native paired field differs: '+key)
            positions,_=core.get_rope_index(a.input_ids,a.image_grid_thw,None,attention_mask=a.attention_mask)
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0,deepstack_calls=0)

            def features(pixel_values,image_grid_thw=None):
                if audit['fusion_calls'] or not torch.equal(pixel_values,a.pixel_values) or not torch.equal(image_grid_thw,b.image_grid_thw):
                    raise ValueError('Unexpected/repeated native visual prefill')
                af,ad=native(pixel_values,image_grid_thw);bf,bd=native(b.pixel_values,b.image_grid_thw)
                if len(af)!=1 or len(bf)!=1 or len(ad)!=3 or len(bd)!=3:raise ValueError('Expected one image plus three DeepStack levels')
                fused=raw_sum(af[0],bf[0]);deep=[raw_sum(x,y) for x,y in zip(ad,bd)]
                state.update(fused=fused,deep=deep)
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,af[0]+bf[0]),
                    feature_shape=list(fused.shape),deepstack_shapes=[list(x.shape) for x in deep],
                    all_deepstack_raw_sum_exact=all(torch.equal(z,x+y) for x,y,z in zip(ad,bd,deep)),grid=image_grid_thw.tolist())
                if self.capture:state.update(rgb_final=af[0].clone(),thermal_final=bf[0].clone(),rgb_deep=[x.clone() for x in ad],thermal_deep=[x.clone() for x in bd])
                return (fused,),deep

            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]==1:return
                mask=a.input_ids==self.model.config.image_token_id
                native_embeds=self.model.get_input_embeddings()(a.input_ids)
                actual_deep=kwargs.get('deepstack_visual_embeds')
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,
                    language_image_slots_exact=torch.equal(hidden[mask],state['fused']),
                    nonimage_slots_native=torch.equal(hidden[~mask],native_embeds[~mask]),
                    native_positions_equal=torch.equal(kwargs['position_ids'],positions),
                    native_visual_mask_equal=torch.equal(kwargs['visual_pos_masks'],mask),
                    deepstack_language_bundle_exact=actual_deep is not None and len(actual_deep)==3 and all(torch.equal(x,y) for x,y in zip(actual_deep,state['deep'])))
                if not all(audit[k] for k in ['language_image_slots_exact','nonimage_slots_native','native_positions_equal','native_visual_mask_equal','deepstack_language_bundle_exact']):
                    raise ValueError('Actual native language/image/DeepStack inputs differ')
                if self.capture:state.update(language_input=hidden.clone(),input_ids=a.input_ids.clone(),position_ids=kwargs['position_ids'].clone())

            def deepstack(hidden,visual_pos_masks,visual_embeds):
                i=audit['deepstack_calls']
                if i>=3 or not torch.equal(visual_embeds,state['deep'][i]):raise ValueError('Actual DeepStack injection differs')
                before=hidden.clone();result=native_deep(hidden,visual_pos_masks,visual_embeds)
                exact=torch.equal(result[visual_pos_masks],before[visual_pos_masks]+state['deep'][i])
                text=torch.equal(result[~visual_pos_masks],before[~visual_pos_masks])
                if not exact or not text:raise ValueError('Actual native DeepStack residual update differs')
                audit['deepstack_calls']+=1
                audit.setdefault('deepstack_actual_updates_exact',[]).append(exact)
                audit.setdefault('deepstack_nonvisual_slots_unchanged',[]).append(text)
                return result

            handles.append(lm.register_forward_pre_hook(language,with_kwargs=True))
            core.get_image_features=features;lm._deepstack_process=deepstack
            result=self.generate(a,w,h)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls']) or audit['deepstack_calls']!=3:
                raise ValueError('Native fusion/consumer call counts differ: '+str(audit))
            if self.capture:
                state.update(rgb_pixels=a.pixel_values.clone(),thermal_pixels=b.pixel_values.clone(),grid=a.image_grid_thw.clone())
                self.captured=state
            self.last_fusion_audit=audit
            return dict(**result,width=w,height=h,input_phrase=prepare_phrase(expression),task_prompt=query,prompt=query,rendered_chat_prompt=prompt,
                image_grid_thw=a.image_grid_thw.tolist(),input_tokens=int(a.input_ids.shape[1]),output_tokens=len(result['response_token_ids']),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            for obj,name,had,value in saved:
                if had:setattr(obj,name,value)
                else:delattr(obj,name)
            self.lock.release()
