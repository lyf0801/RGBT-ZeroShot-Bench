"""Current aligned Keye inference; frozen complete visual+mlp_AR raw RGB+T sum."""
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from keye_vl_utils import process_vision_info
from keye15_runtime import KeyeRuntime
from rec_prompts_and_boxes import task_prompt,keye_boxes,TASK_TEMPLATE

ROOT=Path(__file__).resolve().parents[1]
PROMPT=TASK_TEMPLATE
build_prompt=task_prompt

def raw_sum(a,b):
    if (a.shape,a.dtype,a.device)!=(b.shape,b.dtype,b.device):raise ValueError('Paired native feature layouts differ')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite native visual features')
    fused=a+b
    if not torch.isfinite(fused).all():raise ValueError('Nonfinite raw fusion')
    return fused

class Runtime(KeyeRuntime):
    def __init__(self,device='cuda:0'):
        import transformers
        if transformers.__version__!='4.56.2':raise ValueError('Use unchanged current Keye dependencies (TF4.56.2)')
        super().__init__(ROOT/'checkpoints/keye-vl-1_5-8b',device)
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
        if self.model.dtype!=torch.bfloat16:raise ValueError('Native BF16 weights required')
        if self.model.config._attn_implementation!='flash_attention_2':raise ValueError('Native FA2 required')

    def inputs(self,image,expression):
        sent=task_prompt(expression)+' /no_think'
        messages=[dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=sent)])]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        images,videos,extra=process_vision_info(messages)
        return prompt,self.processor(text=[prompt],images=images,videos=videos,padding=True,return_tensors='pt',**extra).to(self.device)

    @torch.inference_mode()
    def native(self,path,expression,seed):return super().__call__(path,expression,seed)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression,seed):
        with Image.open(rgb_path) as source:image=source.convert('RGB')
        w,h=image.size
        if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired repeat3 thermal required')
        if not self.lock.acquire(False):raise RuntimeError('Concurrent/reentrant Keye request forbidden')
        visual=self.model.visual;projector=self.model.mlp_AR;language=self.model.model
        native_visual=visual.forward;native_project=projector.forward;native_generate=self.model.generate
        saved=[(obj,name,name in obj.__dict__,obj.__dict__.get(name)) for obj,name in [(visual,'forward'),(projector,'forward'),(self.model,'generate')]]
        handles=[]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            prompt,a=self.inputs(image,expression);tprompt,b=self.inputs(Image.fromarray(thermal),expression)
            if prompt!=tprompt or set(a)!=set(b):raise ValueError('Paired native chat differs')
            for k in set(a)-{'pixel_values'}:
                if not torch.equal(a[k],b[k]):raise ValueError('Native paired grid/text field differs: '+k)
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,rgb_projector_calls=0,thermal_projector_calls=0,fusion_calls=0,language_prefill_calls=0,generation_calls=0)

            def vision(*args,**kwargs):
                if args or audit['rgb_encoder_calls']:raise ValueError('Unexpected repeated native vision call')
                if not torch.equal(kwargs['pixel_values'],a['pixel_values'].to(visual.dtype).unsqueeze(0)) or not torch.equal(kwargs['image_grid_thw'],a['image_grid_thw']):raise ValueError('Actual author pixels/grid differ from independently prepared native input')
                rgb=native_visual(**kwargs)
                thermal_kwargs=dict(kwargs,pixel_values=b['pixel_values'].to(visual.dtype).unsqueeze(0))
                tir=native_visual(**thermal_kwargs)
                state['thermal_visual']=tir.last_hidden_state
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,native_pixel_tensor_equal=True)
                if self.capture:state.update(vision_kwargs=kwargs,rgb_visual=rgb.last_hidden_state,thermal_vision_kwargs=thermal_kwargs)
                return rgb

            def project(features,grid):
                if audit['fusion_calls'] or not torch.equal(grid,a['image_grid_thw']):raise ValueError('Unexpected native projector call')
                rgb=native_project(features,grid);tir=native_project(state['thermal_visual'],grid);fused=raw_sum(rgb,tir)
                state['fused']=fused
                audit.update(rgb_projector_calls=1,thermal_projector_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,rgb+tir),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),grid=grid.tolist())
                if self.capture:state.update(rgb_projected=rgb.clone(),thermal_projected=tir.clone())
                return fused

            def language_input(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]==1:return
                mask=a['input_ids']==self.model.config.image_token_id;original=self.model.get_input_embeddings()(a['input_ids'])
                positions,_=self.model.get_rope_index(a['input_ids'],a['image_grid_thw'],None,a['attention_mask'])
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,
                    language_image_slots_exact=torch.equal(hidden[mask],state['fused'].to(hidden.dtype)),nonimage_slots_native=torch.equal(hidden[~mask],original[~mask]),native_positions_equal=torch.equal(kwargs['position_ids'],positions),native_attention_mask_equal=torch.equal(kwargs['attention_mask'],a['attention_mask']))
                if not all(audit[k] for k in ['language_image_slots_exact','nonimage_slots_native','native_positions_equal','native_attention_mask_equal']):raise ValueError('Actual native language inputs differ')
                if self.capture:state.update(language_input=hidden.clone(),positions=kwargs['position_ids'].clone())

            def generate(**kwargs):
                audit['generation_calls']+=1
                if kwargs.get('max_new_tokens')!=1024 or set(kwargs)!=set(a)|{'max_new_tokens'}:raise ValueError('Current native generation contract differs')
                if any(not torch.equal(kwargs[k],v) for k,v in a.items()):raise ValueError('Actual author generation inputs differ')
                ids=native_generate(**kwargs)
                state['output_ids']=ids[:,a['input_ids'].shape[1]:].clone()
                return ids

            handles.append(language.register_forward_pre_hook(language_input,with_kwargs=True))
            visual.forward=vision;projector.forward=project;self.model.generate=generate
            result=super().__call__(rgb_path,expression,seed)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','rgb_projector_calls','thermal_projector_calls','fusion_calls','language_prefill_calls','generation_calls']):raise ValueError('Native call counts differ: '+str(audit))
            if result['rendered_chat_prompt']!=prompt or result['query']!=task_prompt(expression):raise ValueError('Current author text differs')
            raw=self.processor.batch_decode(state['output_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)[0]
            if raw!=result['response_with_special_tokens']:raise ValueError('Native generated response differs')
            if self.capture:state.update(inputs=a,thermal_inputs=b);self.captured=state
            self.last_fusion_audit=audit
            result.pop('host_call_seconds',None)
            return dict(**result,input_phrase=expression,sample_seed=seed,response_token_ids=state['output_ids'][0].cpu().tolist(),fusion_audit=audit,image_grid_thw=a['image_grid_thw'].tolist())
        finally:
            for hook in handles:hook.remove()
            for obj,name,had,value in saved:
                if had:setattr(obj,name,value)
                else:delattr(obj,name)
            self.lock.release()
