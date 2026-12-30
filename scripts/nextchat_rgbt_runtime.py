"""Frozen author NExT-Chat REC: complete CLIP/projector A+B before Llama."""
import os,threading
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from nextchat_runtime import build_runtime,REPO_COMMIT,WEIGHT_REVISION,CLIP_REVISION
ROOT=Path(__file__).resolve().parents[1]
COMMIT=REPO_COMMIT
TASK='Where is {expression} in the image?'
def build_prompt(expression):return TASK.format(expression=expression)
def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired feature layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw sum')
    return out
@contextmanager
def scoped(obj,name,replacement):
    present=name in obj.__dict__;saved=obj.__dict__.get(name);setattr(obj,name,replacement)
    try:yield
    finally:
        if present:setattr(obj,name,saved)
        else:delattr(obj,name)
def decode(raw,w,h):
    if w<=0 or h<=0:raise ValueError('Invalid original dimensions')
    value=torch.as_tensor(raw,dtype=torch.float32)
    if value.shape!=(4,):raise ValueError('Native REC must return exactly one four-coordinate vector')
    square=value.clone()*max(w,h);pad=(max(w,h)-min(w,h))//2
    if w<h:square[[0,2]]-=pad
    elif w>h:square[[1,3]]-=pad
    box=square.tolist()
    if not torch.isfinite(square).all() or box[2]<=box[0] or box[3]<=box[1]:box=None
    return dict(pred_xyxy=box,raw_normalized_xyxy=value.tolist())

class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=str(device)
        if self.device!='cuda:0':raise ValueError('Author interactive uses logical cuda:0; select physical GPU with CUDA_VISIBLE_DEVICES')
        torch.cuda.set_device(0);torch.set_num_threads(4)
        # The unchanged author loader writes param.json to cwd. Keep it outside originals.
        work=ROOT/'runs/task_tmp/nextchat_rgbt_loader';work.mkdir(parents=True,exist_ok=True)
        audit={}
        import types,sys
        try:import gradio
        except ModuleNotFoundError:sys.modules['gradio']=types.ModuleType('gradio')
        sys.path.insert(0,str(ROOT/'vendor/NextChat'))
        from mllm.models.nextchat.nextchat_seg import NextChatForSegLM
        native=NextChatForSegLM.from_pretrained
        def load(cls,*args,**kwargs):
            model,info=native(*args,**kwargs,output_loading_info=True);audit.update(info)
            if any(info.get(k) for k in ['missing_keys','mismatched_keys','error_msgs']) or any(not k.startswith('model.vision_tower.') for k in info.get('unexpected_keys',[])):raise ValueError('Native NExT-Chat checkpoint load mismatch: '+str(info))
            return model
        old=Path.cwd()
        try:
            os.chdir(work)
            with scoped(NextChatForSegLM,'from_pretrained',classmethod(load)):
                self.model,self.preprocessor,self.model_args,self.prepare_interactive=build_runtime(ROOT/'checkpoints/nextchat-7b-336',ROOT/'checkpoints/clip-vit-large-patch14-336',ROOT/'checkpoints/sam/sam_vit_h_4b8939.pth')
        finally:os.chdir(old)
        if set(audit).isdisjoint(['missing_keys','error_msgs']):raise ValueError('Checkpoint loading audit missing')
        vision_state=self.model.model.get_vision_tower().state_dict()
        if set(audit['unexpected_keys'])!={'model.vision_tower.'+k for k in vision_state}:raise ValueError('Native constructor reload set differs')
        clip=torch.load(ROOT/'checkpoints/clip-vit-large-patch14-336/pytorch_model.bin',map_location='cpu')
        if any(k not in clip or not torch.equal(v.cpu(),clip[k].to(torch.float16).to(v.dtype)) for k,v in vision_state.items()):raise ValueError('Reloaded official CLIP tensors differ')
        audit['native_CLIP_reinitialized_by_author_builder']=True;audit['reloaded_official_CLIP_tensors_exact']=len(vision_state);audit['native_CLIP_cast_order']='FP32 -> FP16 -> BF16'
        del clip
        self.loading=audit;self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved parameters')
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
    def prepare(self,image,expression):
        conv=self.prepare_interactive(self.model_args,self.preprocessor);conv.set_image(image);conv.append_message('human',build_prompt(expression))
        inputs=conv.to_model_input();inputs['use_cache']=True
        if inputs.get('attention_mask') is None:inputs['attention_mask']=torch.ones_like(inputs['input_ids'])
        return inputs
    @torch.inference_mode()
    def native(self,image,expression):
        inputs=self.prepare(image,expression);raw=self.model.generate_rec(**inputs)
        if raw.shape!=(1,4):raise ValueError('Native REC must return one box')
        return dict(**decode(raw[0].float().cpu(),image.width,image.height),width=image.width,height=image.height)
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent runtime call forbidden')
        handles=[]
        try:
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Stored uint8 repeated3 T and paired geometry required')
            inputs=self.prepare(image,expression);other=self.prepare(Image.fromarray(thermal),expression)
            if not torch.equal(inputs['input_ids'],other['input_ids']) or not torch.equal(inputs['attention_mask'],other['attention_mask']):raise ValueError('Image-independent native text differs')
            core=self.model.model;vision=core.get_vision_tower();projector=core.mm_projector
            dtype=vision.vision_model.embeddings.patch_embedding.weight.dtype
            a=inputs['images'].to(dtype=dtype);b=other['images'].to(dtype=dtype)
            if a.shape!=b.shape or a.shape!=(1,3,336,336):raise ValueError('Native336 paired processing required')
            native=projector.forward;state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,language_prefill_calls=0,location_head_calls=0,sam_image_encoder_calls=0)
            def project(features):
                if features.ndim==2:
                    if features.shape!=(256,1024) or torch.count_nonzero(features):raise ValueError('Unexpected native dummy projection')
                    return native(features)
                if 'fused' in state or features.shape!=(1,576,1024):raise ValueError('Unexpected native CLIP patch projection')
                x=native(features)
                out=vision(b,output_hidden_states=True)
                y=native(out.hidden_states[core.config.mm_vision_select_layer][:,1:])
                value=raw_sum(x,y);state.update(fused=value)
                audit.update(raw_sum_exact=torch.equal(value,x+y),feature_shape=list(value.shape))
                if self.capture:state.update(rgb_features=x,thermal_features=y)
                return value
            def vision_input(module,args,kwargs):
                tensor=args[0] if args else kwargs['pixel_values']
                count=audit['rgb_encoder_calls']+audit['thermal_encoder_calls']
                if count==0 and torch.equal(tensor,a):audit['rgb_encoder_calls']=1
                elif count==1 and torch.equal(tensor,b):audit['thermal_encoder_calls']=1
                else:raise ValueError('Unexpected native vision invocation')
            def first_language(module,args,kwargs):
                hidden=args[0] if args else kwargs['hidden_states']
                ids=torch.cat([inputs['input_ids'],torch.tensor([[673,29901,32003,32004,29889,2]],device=self.device,dtype=inputs['input_ids'].dtype)],dim=1)
                expected=core.embed_tokens(ids).clone();patch=ids==vision.config.im_patch_token
                if patch.sum()!=576:raise ValueError('Native image token layout differs')
                expected[patch]=state['fused'].reshape(-1,expected.shape[-1])
                if not torch.equal(hidden,expected):raise ValueError('Actual first language image/text embeddings differ')
                audit['language_prefill_calls']+=1;audit['actual_language_inputs_exact']=True
                if self.capture:state.update(language_input=hidden.clone(),appended_input_ids=ids,first_layer_kwargs={k:v.clone() if torch.is_tensor(v) else v for k,v in kwargs.items()})
            def loc_input(module,args):
                audit['location_head_calls']+=1
                if args[0].shape!=(1,4096):raise ValueError('Native location selection differs')
                if self.capture:state['location_head_input']=args[0].clone()
            def no_sam(module,args):
                audit['sam_image_encoder_calls']+=1;raise ValueError('REC must not execute SAM segmentation')
            handles.append(vision.register_forward_pre_hook(vision_input,with_kwargs=True))
            handles.append(core.layers[0].register_forward_pre_hook(first_language,with_kwargs=True))
            handles.append(self.model.loc_decoder.register_forward_pre_hook(loc_input))
            handles.append(self.model.sam.model.image_encoder.register_forward_pre_hook(no_sam))
            with scoped(projector,'forward',project):raw=self.model.generate_rec(**inputs)
            if raw.shape!=(1,4) or any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls','location_head_calls']) or audit['sam_image_encoder_calls']!=0:raise ValueError('Native REC execution differs '+str(audit))
            self.last_fusion_audit=audit
            if self.capture:state.update(inputs=inputs,thermal_inputs=other,raw=raw.clone());self.captured=state
            return dict(**decode(raw[0].float().cpu(),w,h),width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),input_ids=inputs['input_ids'][0].tolist(),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            self.lock.release()
