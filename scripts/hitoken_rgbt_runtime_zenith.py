"""Hi-Token: frozen native Qwen2.5 visual+merger RGB/T raw sum before text."""
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from hitoken_protocol import build_prompt,parse_response
ROOT=Path(__file__).resolve().parents[1]


def raw_sum(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
        raise ValueError('Native RGB/T visual shape/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual features')
    fused=a+b
    if not torch.isfinite(fused).all():raise ValueError('Nonfinite raw RGB+T sum')
    return fused


def validate_pair(rgb_path,thermal):
    with Image.open(rgb_path) as im:w,h=im.size
    if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3):raise ValueError('Paired original uint8 geometry differs')
    if not(np.array_equal(thermal[:,:,0],thermal[:,:,1]) and np.array_equal(thermal[:,:,0],thermal[:,:,2])):
        raise ValueError('Thermal channels must repeat the stored first channel')


class Runtime:
    def __init__(self,device='cuda:0'):
        from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
        self.device=torch.device(device);torch.cuda.set_device(self.device)
        self.processor=AutoProcessor.from_pretrained(ROOT/'checkpoints/hi-token',local_files_only=True)
        self.model,info=Qwen2_5_VLForConditionalGeneration.from_pretrained(ROOT/'checkpoints/hi-token',
            torch_dtype='auto',device_map=device,local_files_only=True,output_loading_info=True)
        self.model.eval().requires_grad_(False)
        if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):
            raise ValueError('Native checkpoint loading mismatch: '+str(info))
        self.loading=info
        tokens=[f'<{axis}_{place}_{digit}>' for axis in ('x','y') for place in ('hundreds','tens','ones') for digit in range(10)]
        ids=[self.processor.tokenizer.encode(t,add_special_tokens=False) for t in tokens]
        if any(len(x)!=1 for x in ids) or len({x[0] for x in ids})!=60:raise ValueError('Native 60 coordinate token vocabulary differs')
        self.coordinate_token_ids={t:x[0] for t,x in zip(tokens,ids)}
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()

    def inputs(self,image,expression):
        query=build_prompt(expression)
        messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=query)])]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        batch=self.processor(text=[prompt],images=[image],padding=True,return_tensors='pt').to(self.device)
        return query,prompt,batch

    def generate(self,inputs,w,h):
        generated=self.model.generate(**inputs,max_new_tokens=128,do_sample=False,use_cache=True)
        response_ids=generated[:,inputs.input_ids.shape[1]:]
        response=self.processor.batch_decode(response_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)[0]
        return dict(response=response,response_token_ids=response_ids[0].cpu().tolist(),**parse_response(response,w,h))

    @torch.inference_mode()
    def native(self,path,expression):
        with Image.open(path) as im:image=im.convert('RGB')
        query,prompt,inputs=self.inputs(image,expression)
        return dict(**self.generate(inputs,*image.size),input_phrase=expression,query=query,rendered_chat_prompt=prompt)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        validate_pair(rgb_path,thermal)
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent/reentrant Hi-Token requests unsupported')
        core=self.model.model;native=core.get_image_features;handles=[]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval weights required')
            with Image.open(rgb_path) as im:image=im.convert('RGB')
            query,prompt,rgb_inputs=self.inputs(image,expression)
            t_query,t_prompt,t_inputs=self.inputs(Image.fromarray(thermal),expression)
            if query!=t_query or prompt!=t_prompt or set(rgb_inputs)!=set(t_inputs):raise ValueError('Native paired chats/fields differ')
            for key in set(rgb_inputs)-{'pixel_values'}:
                if not torch.equal(rgb_inputs[key],t_inputs[key]):raise ValueError('Native paired field differs: '+key)
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0,native_positions_equal=True)

            def paired_features(pixel_values,image_grid_thw=None):
                if audit['fusion_calls']:raise ValueError('Repeated native visual prefill')
                if not torch.equal(image_grid_thw,t_inputs['image_grid_thw']):raise ValueError('Native visual grids differ')
                if not torch.equal(pixel_values,rgb_inputs['pixel_values']):raise ValueError('Actual RGB processor pixels differ')
                a=native(pixel_values,image_grid_thw);b=native(t_inputs['pixel_values'],t_inputs['image_grid_thw'])
                if len(a)!=1 or len(b)!=1:raise ValueError('Exactly one native image group required')
                fused=raw_sum(a[0],b[0]);state['fused']=fused
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,
                    raw_sum_exact=torch.equal(fused,a[0]+b[0]),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),
                    pixel_shape=list(pixel_values.shape),grid=image_grid_thw.tolist())
                if self.capture:state.update(rgb_pixels=pixel_values.detach().clone(),thermal_pixels=t_inputs['pixel_values'].detach().clone(),
                    grid=image_grid_thw.detach().clone(),rgb_features=a[0].detach().clone(),thermal_features=b[0].detach().clone())
                return (fused,)

            def core_input(module,args,kwargs):
                ids=kwargs.get('input_ids',args[0] if args else None)
                if ids is not None and ids.shape[1]>1:
                    if 'ids' in state:raise ValueError('Repeated language prefill')
                    state['ids']=ids.detach().clone()

            def language_input(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]==1:return
                ids=state['ids'];mask=ids==self.model.config.image_token_id
                if not torch.equal(ids,rgb_inputs.input_ids):raise ValueError('Actual native language input IDs differ')
                if int(mask.sum())!=state['fused'].shape[0]:raise ValueError('Actual image slot count differs')
                image_exact=torch.equal(hidden[mask],state['fused'])
                base=self.model.get_input_embeddings()(ids);text_exact=torch.equal(hidden[~mask],base[~mask])
                if not image_exact or not text_exact:raise ValueError('Actual LLM input is not raw image sum plus native text')
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,language_image_slots_exact=image_exact,nonimage_slots_native=text_exact)
                if self.capture:state.update(language_input=hidden.detach().clone(),native_embeddings=base.detach().clone())

            handles.append(core.register_forward_pre_hook(core_input,with_kwargs=True))
            handles.append(core.language_model.register_forward_pre_hook(language_input,with_kwargs=True))
            core.get_image_features=paired_features
            result=self.generate(rgb_inputs,*image.size)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls']):
                raise ValueError('Native fusion/consumer call count differs: '+str(audit))
            self.last_fusion_audit=audit;self.captured=state if self.capture else None
            return dict(**result,input_phrase=expression,query=query,rendered_chat_prompt=prompt,fusion_audit=audit)
        finally:
            core.get_image_features=native
            for handle in handles:handle.remove()
            self.lock.release()
