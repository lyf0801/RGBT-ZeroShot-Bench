"""Native MiniGPT-v2: frozen complete EVA+norm+pack4+projection raw sum."""
import ast,threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
from evaluate_minigptv2 import parse_box
ROOT=Path(__file__).resolve().parents[1]
TASK='[refer] give me the location of {expression}'
COMMIT='d94738a7626ec43eba6c2cddf3cd2043f1a9689a'
def build_prompt(expression):return TASK.format(expression=expression)
def chat_prompt(expression):return '<s>[INST] <Img><ImageHere></Img> '+build_prompt(expression)+' [/INST]'
def parse_response(answer,w,h):return dict(pred_xyxy=parse_box(answer,w,h))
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

def build_native(device):
    """Execute unchanged current singlemodal initialization AST, record loading only."""
    from minigpt4.models.modeling_llama import LlamaForCausalLM
    source=ROOT/'scripts/evaluate_minigptv2_thermal_zenith.py';tree=ast.parse(source.read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    block=next(n for n in main.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='pending')
    import os,sys
    ns=dict(ROOT=ROOT,vendor=ROOT/'vendor/MiniGPT-4',os=os,sys=sys,torch=torch,a=SimpleNamespace(llama_model=ROOT/'checkpoints/llama2-7b-chat',checkpoint=ROOT/'checkpoints/minigpt-v2/checkpoint_stage3.pth',device=device))
    audit={};native_load=LlamaForCausalLM.from_pretrained;native_state=torch.nn.Module.load_state_dict
    def load(cls,*args,**kwargs):
        if 'output_loading_info' in kwargs:raise ValueError('Unexpected native loading flag')
        model,info=native_load(*args,**kwargs,output_loading_info=True);audit['llama']=info
        if any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise ValueError('Native Llama checkpoint mismatch: '+str(info))
        return model
    def load_state(module,state,*args,**kwargs):
        result=native_state(module,state,*args,**kwargs)
        if type(module).__name__=='VisionTransformer' and type(module).__module__=='minigpt4.models.eva_vit':audit['eva']=dict(missing_keys=result.missing_keys,unexpected_keys=result.unexpected_keys,source_tensors=len(state))
        if type(module).__name__=='MiniGPTv2':
            actual=module.state_dict()
            if result.unexpected_keys or any(k not in actual or not torch.equal(actual[k].cpu(),v.to(actual[k].dtype).cpu()) for k,v in state.items()):raise ValueError('Stage3 learned tensor differs')
            if any(not k.startswith(('visual_encoder.','llama_model.','ln_vision.')) for k in result.missing_keys) or any('lora_' in k for k in result.missing_keys):raise ValueError('Uninitialized MiniGPT learned parameters: '+str(result.missing_keys))
            # Author initializes this frozen LayerNorm to identity; stage3 deliberately omits it.
            if module.ln_vision.weight.requires_grad or module.ln_vision.bias.requires_grad or not torch.equal(module.ln_vision.weight,torch.ones_like(module.ln_vision.weight)) or not torch.equal(module.ln_vision.bias,torch.zeros_like(module.ln_vision.bias)):raise ValueError('Author frozen identity vision norm differs')
            audit['stage3']=dict(loaded_tensors=len(state),missing_frozen_base_keys=result.missing_keys,unexpected_keys=result.unexpected_keys,all_release_tensors_equal=True)
        return result
    with scoped(LlamaForCausalLM,'from_pretrained',classmethod(load)),scoped(torch.nn.Module,'load_state_dict',load_state):
        exec(compile(ast.Module(body=block.body,type_ignores=[]),str(source),'exec'),ns)
    if set(audit)!={'llama','eva','stage3'}:raise ValueError('Incomplete native initialization audit '+str(audit.keys()))
    return ns['model'],ns['processor'],audit

class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=str(device);torch.cuda.set_device(torch.device(device));torch.set_num_threads(4)
        self.model,self.processor,self.loading=build_native(device)
        self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved parameters')
        self.core=self.model.llama_model.base_model.model
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
    def native_prompt(self,expression):
        from minigpt4.conversation.conversation import CONV_VISION_minigptv2
        conv=CONV_VISION_minigptv2.copy();conv.system=''
        conv.append_message(conv.roles[0],'<Img><ImageHere></Img> '+build_prompt(expression));conv.append_message(conv.roles[1],None)
        value=conv.get_prompt()
        if value!=chat_prompt(expression):raise ValueError('Author chat template differs')
        return value
    @torch.inference_mode()
    def native(self,image,expression):
        prompt=self.native_prompt(expression);pixels=self.processor(image).unsqueeze(0).to(self.device)
        response=self.model.generate(pixels,[prompt],max_new_tokens=20,do_sample=False,num_beams=1)[0]
        return dict(response=response,prompt=prompt,**parse_response(response,image.width,image.height))
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent runtime call forbidden')
        handles=[]
        try:
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Stored uint8 repeated3 T and paired geometry required')
            a=self.processor(image).unsqueeze(0).to(self.device);b=self.processor(Image.fromarray(thermal)).unsqueeze(0).to(self.device)
            if a.shape!=b.shape or a.shape!=(1,3,448,448):raise ValueError('Original native448 preprocessing required')
            prompt=self.native_prompt(expression);native=self.model.encode_img
            audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,language_prefill_calls=0);state={}
            def encode(pixels):
                if audit['rgb_encoder_calls'] or not torch.equal(pixels,a):raise ValueError('Unexpected original image invocation')
                x,xmask=native(pixels);y,ymask=native(b)
                if not torch.equal(xmask,ymask):raise ValueError('Paired visual masks differ')
                value=raw_sum(x,y);state.update(fused=value)
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,raw_sum_exact=torch.equal(value,x+y),feature_shape=list(value.shape))
                if self.capture:state.update(rgb_features=x,thermal_features=y,visual_mask=xmask.clone())
                return value,xmask
            def language(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None:return
                if audit['language_prefill_calls']:raise ValueError('Multiple native language prefills')
                parts=prompt.split('<ImageHere>');assert len(parts)==2
                tokens=[self.model.llama_tokenizer(part,return_tensors='pt',add_special_tokens=i==0).to(self.device).input_ids for i,part in enumerate(parts)]
                expected=torch.cat([self.model.embed_tokens(tokens[0]),state['fused'],self.model.embed_tokens(tokens[1])],dim=1)
                mask=torch.ones(expected.shape[:2],dtype=torch.int,device=expected.device)
                if not torch.equal(hidden,expected) or not torch.equal(kwargs.get('attention_mask'),mask):raise ValueError('Actual language image/text/mask differs')
                audit['language_prefill_calls']+=1;audit['actual_language_inputs_exact']=True
                if self.capture:state.update(language_input=hidden.clone(),attention_mask=mask,tokens=tokens)
            handles.append(self.core.register_forward_pre_hook(language,with_kwargs=True))
            with scoped(self.model,'encode_img',encode):response=self.model.generate(a,[prompt],max_new_tokens=20,do_sample=False,num_beams=1)[0]
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls']):raise ValueError('Native calls differ '+str(audit))
            self.last_fusion_audit=audit
            if self.capture:state.update(inputs=a,thermal_inputs=b,chat_prompt=prompt);self.captured=state
            return dict(response=response,**parse_response(response,w,h),width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),chat_prompt=prompt,fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            self.lock.release()
