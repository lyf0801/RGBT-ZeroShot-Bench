"""Frozen native Ovis2.5: RGB+T after complete soft-visual embedding, before LLM."""
from pathlib import Path
import hashlib,sys,threading
import numpy as np
from PIL import Image
import torch
from evaluate_ovis25 import decode_boxes
ROOT=Path(__file__).resolve().parents[1]
PROMPT='Find the <ref>{expression}</ref> in the image. Please provide the bounding box coordinates.'
def prepare_phrase(expression):return ' '.join(str(expression).split())
def build_prompt(expression):return PROMPT.format(expression=prepare_phrase(expression))
def raw_sum(a,b):
    if not a.is_floating_point() or not b.is_floating_point() or a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('RGB/T continuous feature layout/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual feature')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw visual sum')
    return out

class Runtime:
    def __init__(self,device='cuda:0'):
        import transformers
        from transformers import AutoModelForCausalLM
        from transformers.utils import is_flash_attn_2_available
        if transformers.__version__!='4.51.3':raise ValueError('Use current original Ovis transformers4.51.3 dependencies')
        if is_flash_attn_2_available():raise ValueError('Current original Ovis uses native SDPA fallback without flash-attn; dependency drift')
        self.device=torch.device(device);torch.cuda.set_device(self.device);torch.set_num_threads(4);torch.manual_seed(0)
        model,info=AutoModelForCausalLM.from_pretrained(str(ROOT/'checkpoints/ovis2.5-9b'),torch_dtype=torch.bfloat16,trust_remote_code=True,low_cpu_mem_usage=True,local_files_only=True,output_loading_info=True)
        if any(info.values()):raise ValueError('Native strict checkpoint load failed: '+str(info))
        self.model=model.eval().requires_grad_(False).to(self.device);self.loading=info
        self.module=sys.modules[type(model).__module__]
        if Path(self.module.__file__).read_bytes()!=(ROOT/'checkpoints/ovis2.5-9b/modeling_ovis2_5.py').read_bytes():raise ValueError('Actual imported remote model differs from checkpoint')
        if any(p.is_meta for p in model.parameters()):raise ValueError('Unresolved native weights')
        if len(model.visual_tokenizer.vit.vision_model.encoder.layers)!=27 or model.config.hidden_size!=4096:raise ValueError('Pinned native architecture differs')
        if model.vte.weight.dtype!=torch.bfloat16 or model.get_wte().weight.dtype!=torch.bfloat16:raise ValueError('Native VTE and text dtype differ')
        self.lock=threading.Lock();self.capture=False;self.captured=None;self.last_fusion_audit={}

    def inputs(self,image,expression):
        prompt=build_prompt(expression)
        messages=[dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=prompt)])]
        ids,pixels,grids=self.model.preprocess_inputs(messages=messages,add_generation_prompt=True,enable_thinking=False)
        rendered=self.model.text_tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return prompt,rendered,ids.to(self.device),pixels.to(device=self.device,dtype=torch.bfloat16),grids.to(self.device)

    def generate(self,ids,pixels,grids,w,h):
        output=self.model.generate(inputs=ids,pixel_values=pixels,grid_thws=grids,enable_thinking=False,enable_thinking_budget=False,do_sample=False,max_new_tokens=1024)
        response=self.model.text_tokenizer.decode(output[0],skip_special_tokens=True)
        pred,error=decode_boxes(response,w,h)
        return dict(response=response,response_token_ids=output[0].cpu().tolist(),pred_xyxy=pred,parse_error=error)

    @torch.inference_mode()
    def native(self,path,expression):
        with Image.open(path) as source:image=source.convert('RGB')
        _,_,ids,pixels,grids=self.inputs(image,expression)
        return self.generate(ids,pixels,grids,*image.size)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        with Image.open(rgb_path) as source:image=source.convert('RGB')
        w,h=image.size
        if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired geometry / repeat3 thermal differs')
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent/reentrant Ovis request forbidden')
        model=self.model;vte=model.vte;native_vte=vte.forward;had='forward' in vte.__dict__;saved=vte.__dict__.get('forward');handles=[]
        try:
            if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen eval model required')
            prompt,rendered,ids,a,grid=self.inputs(image,expression);tp,tr,ti,b,tg=self.inputs(Image.fromarray(thermal),expression)
            if prompt!=tp or rendered!=tr or not torch.equal(ids,ti) or not torch.equal(grid,tg):raise ValueError('Native paired task/layout differs')
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,indicator_embedding_calls=0,language_prefill_calls=0,first_decoder_prefill_calls=0)
            visual_mask=ids==self.module.VISUAL_ATOM_ID
            attention_mask=torch.ne(ids,model.text_tokenizer.pad_token_id)
            expected_positions=attention_mask.long().cumsum(-1)-1;expected_positions.masked_fill_(~attention_mask,1)

            def visual_input(module,args,kwargs):
                pixels=args[0] if args else kwargs['pixel_values'];grids=args[1] if len(args)>1 else kwargs['grid_thws']
                n=audit['rgb_encoder_calls']+audit['thermal_encoder_calls']
                if n>=2 or not torch.equal(pixels,a if n==0 else b) or not torch.equal(grids,grid):raise ValueError('Unexpected/repeated native visual encoding')
                audit['rgb_encoder_calls' if n==0 else 'thermal_encoder_calls']+=1

            def embedding(tokens):
                if not tokens.is_floating_point():
                    if audit['indicator_embedding_calls'] or not torch.equal(tokens,model.indicator_token_indices):raise ValueError('Unexpected integer visual indicator call')
                    audit['indicator_embedding_calls']+=1;result=native_vte(tokens);state['indicators']=result;return result
                if audit['fusion_calls'] or audit['rgb_encoder_calls']!=1 or audit['thermal_encoder_calls']!=0:raise ValueError('Unexpected continuous visual embedding call')
                rgb=native_vte(tokens);thermal_tokens=model.visual_tokenizer(b,tg);t=native_vte(thermal_tokens)
                if rgb.dtype!=model.get_wte().weight.dtype or rgb.shape!=(int(visual_mask.sum()),4096):raise ValueError('Native complete visual embedding differs')
                fused=raw_sum(rgb,t);state['fused']=fused;audit.update(fusion_calls=1,raw_sum_exact=torch.equal(fused,rgb+t),feature_shape=list(fused.shape),grid=grid.tolist(),soft_visual_vocab=tokens.shape[-1])
                if self.capture:state.update(rgb_features=rgb.clone(),thermal_features=t.clone(),rgb_soft_tokens=tokens.clone(),thermal_soft_tokens=thermal_tokens.clone())
                return fused

            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]==1:return
                expected=model.get_wte()(ids.masked_fill(ids<0,0))
                for i,indicator in enumerate(self.module.INDICATOR_IDS):expected[ids==indicator]=state['indicators'][i]
                expected[visual_mask]=state['fused']
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,actual_language_inputs_exact=torch.equal(hidden,expected),native_attention_mask_equal=torch.equal(kwargs['attention_mask'],attention_mask),indicator_and_text_slots_native=torch.equal(hidden[~visual_mask],expected[~visual_mask]))
                if not all(audit[k] for k in ['actual_language_inputs_exact','native_attention_mask_equal','indicator_and_text_slots_native']):raise ValueError('Actual native language input differs')
                state['expected_multimodal']=expected
                if self.capture:state.update(language_input=hidden.clone(),attention_mask=kwargs['attention_mask'].clone())

            def first_decoder(module,args,kwargs):
                hidden=args[0] if args else kwargs['hidden_states']
                if hidden.shape[1]==1:return
                audit.update(first_decoder_prefill_calls=audit['first_decoder_prefill_calls']+1,actual_first_decoder_inputs_exact=torch.equal(hidden,state['expected_multimodal']),native_language_positions_equal=torch.equal(kwargs['position_ids'],expected_positions))
                if not audit['actual_first_decoder_inputs_exact'] or not audit['native_language_positions_equal']:raise ValueError('Actual native first decoder input/positions differ')
                if self.capture:state.update(position_ids=kwargs['position_ids'].clone(),causal_mask=None if kwargs.get('attention_mask') is None else kwargs['attention_mask'].clone(),rotary=[x.clone() for x in kwargs['position_embeddings']])

            handles.append(model.visual_tokenizer.register_forward_pre_hook(visual_input,with_kwargs=True))
            handles.append(model.llm.register_forward_pre_hook(language,with_kwargs=True))
            handles.append(model.llm.model.layers[0].register_forward_pre_hook(first_decoder,with_kwargs=True))
            vte.forward=embedding
            result=self.generate(ids,a,grid,w,h)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','indicator_embedding_calls','language_prefill_calls','first_decoder_prefill_calls']):raise ValueError('Fusion/consumer counts differ: '+str(audit))
            if self.capture:
                state.update(rgb_pixels=a.clone(),thermal_pixels=b.clone(),input_ids=ids.clone(),grid=grid.clone());self.captured=state
            self.last_fusion_audit=audit
            return dict(**result,width=w,height=h,input_phrase=prepare_phrase(expression),task_prompt=prompt,prompt=prompt,rendered_chat_prompt=rendered,grid_thws=grid.tolist(),input_tokens=int(ids.shape[1]),output_tokens=len(result['response_token_ids']),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            if had:vte.forward=saved
            elif 'forward' in vte.__dict__:del vte.forward
            self.lock.release()
