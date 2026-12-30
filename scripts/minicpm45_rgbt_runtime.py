"""Frozen MiniCPM native sliced SigLIP+Resampler raw sum before text scatter."""
import ast,copy,inspect,sys,textwrap,threading,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoModel,AutoProcessor,AutoTokenizer
from rec_prompts_and_boxes import task_prompt,minicpm_boxes
ROOT=Path(__file__).resolve().parents[1]
def build_prompt(expression):return task_prompt(expression,'minicpm45')
def parse_response(response,w,h):
    # Preserve actual full singlemodal evaluator's strict native box contract.
    from evaluate_minicpm45 import decode_boxes
    pred,error=decode_boxes(response,w,h)
    return dict(pred_xyxy=pred,parse_error=error)
def sample_seed(dataset,split,index):return int(hashlib.sha256(f'{dataset}/{split}/{index}'.encode()).hexdigest()[:8],16)
def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired feature layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw sum')
    return out

def native_prefix(method,kind):
    """Extract unchanged author pure-vision or chat preparation prefix, with no text forward."""
    node=ast.parse(textwrap.dedent(inspect.getsource(method))).body[0]
    node=copy.deepcopy(node);node.decorator_list=[];node.name='author_'+kind
    if kind=='vision':
        stop=next(i for i,n in enumerate(node.body) if isinstance(n,ast.If) and isinstance(n.test,ast.Call) and isinstance(n.test.func,ast.Name) and n.test.func.id=='hasattr')
        node.body=node.body[:stop]+[ast.Return(value=ast.Name(id='vision_hidden_states',ctx=ast.Load()))]
    elif kind=='prepare':
        stops=[i for i,n in enumerate(node.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='inputs' and n.value.func.attr=='pop']
        if len(stops)!=1:raise ValueError('Author chat prefix boundary changed')
        node.body=node.body[:stops[0]+1]+[ast.Return(value=ast.Tuple(elts=[ast.Name(id=k,ctx=ast.Load()) for k in ['inputs','prompts_lists','generation_config']],ctx=ast.Load()))]
    else:raise ValueError(kind)
    tree=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));namespace=dict(method.__globals__)
    exec(compile(tree,inspect.getsourcefile(method),'exec'),namespace)
    return namespace[node.name]

def equal(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    return a==b

class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=str(device);torch.cuda.set_device(torch.device(device));torch.set_num_threads(4);torch.manual_seed(0)
        checkpoint=ROOT/'checkpoints/minicpm-v-4_5'
        self.tokenizer=AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=True,local_files_only=True)
        self.processor=AutoProcessor.from_pretrained(checkpoint,trust_remote_code=True,local_files_only=True)
        self.model,self.loading=AutoModel.from_pretrained(checkpoint,trust_remote_code=True,local_files_only=True,attn_implementation='sdpa',torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,output_loading_info=True)
        if any(self.loading.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError('Checkpoint load mismatch: '+str(self.loading))
        self.model.eval().to(device).requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):raise ValueError('Unresolved checkpoint parameters')
        if self.model.llm.config._attn_implementation!='sdpa' or self.model.vpm.config._attn_implementation!='eager':raise ValueError('Original SDPA language/eager vision required')
        for name in ['modeling_minicpmv.py','modeling_navit_siglip.py','resampler.py','configuration_minicpm.py']:
            actual=Path(inspect.getfile(type(self.model))).parent/name
            if actual.read_bytes()!=(checkpoint/name).read_bytes():raise ValueError('Dynamic author module differs: '+name)
        self.pure_vision=native_prefix(type(self.model).get_vllm_embedding,'vision')
        self.prepare_prefix=native_prefix(type(self.model).chat,'prepare')
        self.lock=threading.Lock();self.capture=False;self.captured=None;self.last_fusion_audit={}
    def chat_args(self,image,expression):
        return dict(image=None,msgs=[dict(role='user',content=[build_prompt(expression),image])],tokenizer=self.tokenizer,processor=self.processor,sampling=True,max_new_tokens=1024,max_inp_length=8192,use_image_id=True,enable_thinking=False)
    def prepare(self,image,expression):return self.prepare_prefix(self.model,**self.chat_args(image,expression))
    def set_seed(self,seed):torch.manual_seed(seed);torch.cuda.manual_seed(seed)
    @torch.inference_mode()
    def native(self,image,expression,seed):
        self.set_seed(seed);response=self.model.chat(**self.chat_args(image,expression))
        return dict(response=response,query=build_prompt(expression),**parse_response(response,image.width,image.height))
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression,seed):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent runtime call forbidden')
        handles=[];component=self.model.resampler;present='forward' in component.__dict__;saved=component.__dict__.get('forward')
        try:
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Stored uint8 repeated3 T and paired source geometry required')
            a,prompts,generation=self.prepare(image,expression);b,tprompts,tgeneration=self.prepare(Image.fromarray(thermal),expression)
            if prompts!=tprompts or generation!=tgeneration or set(a)!=set(b):raise ValueError('Paired task differs')
            for key in set(a)-{'pixel_values'}:
                if not equal(a[key],b[key]):raise ValueError('Native paired token/grid fields differ: '+key)
            tfeatures=self.pure_vision(self.model,b)
            if len(tfeatures)!=1 or not torch.is_tensor(tfeatures[0]):raise ValueError('One original image per branch required')
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=1,language_prefill_calls=0)
            native=component.forward
            def fused(*args,**kwargs):
                if audit['rgb_encoder_calls']:raise ValueError('Multiple native resampler calls')
                rgb=native(*args,**kwargs);value=raw_sum(rgb,tfeatures[0]);state['fused']=value
                audit.update(rgb_encoder_calls=1,raw_sum_exact=torch.equal(value,rgb+tfeatures[0]),feature_shape=list(value.shape),slice_count=int(value.shape[0]),queries_per_slice=int(value.shape[1]))
                if self.capture:state.update(rgb_features=rgb,thermal_features=tfeatures[0])
                return value
            def llm_inputs(module,args,kwargs):
                hidden=kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1]!=a['input_ids'].shape[1]:return
                expected=self.model.llm.model.embed_tokens(a['input_ids']).clone()
                if hasattr(self.model.llm.config,'scale_emb'):expected*=self.model.llm.config.scale_emb
                bounds=a['image_bound'][0];positions=torch.cat([torch.arange(r[0],r[1],device=hidden.device) for r in bounds])
                if len(positions)!=state['fused'].shape[0]*state['fused'].shape[1]:raise ValueError('All global/local image tokens required')
                expected[0,positions]=state['fused'].reshape(-1,hidden.shape[-1]).to(expected.dtype)
                if not torch.equal(hidden,expected) or not equal(kwargs.get('attention_mask'),a.get('attention_mask')):raise ValueError('Actual language image/text/mask differs')
                audit['language_prefill_calls']+=1;audit['actual_language_inputs_exact']=True
                if self.capture:state.update(language_input=hidden.clone(),attention_mask=kwargs.get('attention_mask').clone(),cache_position=kwargs.get('cache_position').clone() if kwargs.get('cache_position') is not None else None)
            component.forward=fused;handles.append(self.model.llm.register_forward_pre_hook(llm_inputs,with_kwargs=True))
            self.set_seed(seed);response=self.model.chat(**self.chat_args(image,expression))
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls']):raise ValueError('Native fusion/prefill counts differ '+str(audit))
            self.last_fusion_audit=audit
            if self.capture:state.update(inputs=a,thermal_inputs=b,generation=generation,chat_prompt=prompts[0]);self.captured=state
            return dict(response=response,**parse_response(response,w,h),width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),chat_prompt=prompts[0],sample_seed=seed,fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            if present:component.forward=saved
            else:component.__dict__.pop('forward',None)
            self.lock.release()
