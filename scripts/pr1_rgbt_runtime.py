"""Original vLLM0.10.2 PR1 visual+merger raw addition; one native language stream."""
from pathlib import Path
from functools import partial,lru_cache
import threading
import numpy as np
from PIL import Image
import torch
from pr1_protocol import build_prompt,parse_response
ROOT=Path(__file__).resolve().parents[1]

@lru_cache(maxsize=1)
def native_processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(ROOT/'checkpoints/pr1-grounding',local_files_only=True)

def chat_prompt(expression):
    messages=[dict(role='user',content=[dict(type='image',image='unused'),dict(type='text',text=build_prompt(expression))])]
    return native_processor().apply_chat_template(messages,tokenize=False,add_generation_prompt=True)

def raw_sum(a,b):
    if not a.is_floating_point() or not b.is_floating_point() or a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired continuous feature layout/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw visual sum')
    return out

def single_image_positions(ids,grid,image_token):
    ids=ids.flatten().cpu();t,h,w=map(int,grid[0]);h//=2;w//=2
    indices=torch.where(ids==image_token)[0];start=int(indices[0]);size=t*h*w
    if len(indices)!=size or not torch.equal(indices,torch.arange(start,start+size)):raise ValueError('Native single image placeholder layout differs')
    before=torch.arange(start).expand(3,-1)
    visual=torch.stack((torch.arange(t).view(-1,1).expand(-1,h*w).reshape(-1),torch.arange(h).view(1,-1,1).expand(t,-1,w).reshape(-1),torch.arange(w).view(1,1,-1).expand(t,h,-1).reshape(-1)))+start
    end=torch.arange(len(ids)-start-size).expand(3,-1)+int(visual.max())+1
    return torch.cat((before,visual,end),dim=1)

def worker_initialize(model):
    model.eval().requires_grad_(False)
    if any(p.is_meta for p in model.parameters()):raise ValueError('Unresolved original vLLM parameters')
    if hasattr(model,'_pr1_rgbt_handles'):raise ValueError('Executor already initialized')
    state_holder={}
    def language(module,args,kwargs):
        state=state_holder.get('pending')
        if not state or state['consumed']>=state['n']:return
        hidden=kwargs.get('inputs_embeds');positions=kwargs.get('positions')
        if hidden is None:raise ValueError('Native language did not receive fused embeddings')
        n=min(hidden.shape[0],state['n']-state['consumed']);offset=state['consumed']
        if not torch.equal(hidden[:n],state['expected'][offset:offset+n]):raise ValueError('Actual language image/text embeddings differ')
        if not torch.equal(positions[...,:n],state['positions'][...,offset:offset+n]):raise ValueError('Actual native MRoPE geometry differs')
        state['consumed']+=n;state['language_calls']+=1
        if state.get('capture'):
            state['actual_embeddings'].append(hidden[:n].detach().cpu().clone());state['actual_positions'].append(positions[...,:n].detach().cpu().clone())
    # Qwen2Model's native torch.compile decorator implements __call__ directly
    # and bypasses nn.Module hooks. The uncompiled native multimodal forward
    # passes these exact inputs_embeds/positions unchanged to that language
    # consumer, so intercept its actual entry rather than altering compilation.
    handle=model.register_forward_pre_hook(language,with_kwargs=True)
    model._pr1_rgbt_handles=[handle];model._pr1_rgbt_state=state_holder
    return dict(parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),vision_blocks=len(model.visual.blocks),dtype=str(next(model.parameters()).dtype),vision_dtype=str(model.visual.dtype),model_class=type(model).__name__,language_class=type(model.language_model.model).__name__)

@torch.inference_mode()
def worker_encode(model,a,b,grid,ids,capture=False):
    holder=model._pr1_rgbt_state
    if holder.get('pending'):raise RuntimeError('Pending native language request')
    if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen native engine required')
    visual=model.visual;device=visual.device
    a=a.to(device=device,dtype=visual.dtype);b=b.to(device=device,dtype=visual.dtype);g=grid.to(device)
    af=visual(a,grid_thw=g);bf=visual(b,grid_thw=g);fused=raw_sum(af,bf)
    ids=ids.flatten().to(device);positions=single_image_positions(ids,grid,model.config.image_token_id).to(device)
    expected=model.language_model.get_input_embeddings(ids)
    mask=ids==model.config.image_token_id
    if fused.shape!=(int(mask.sum()),model.config.hidden_size):raise ValueError('Projected visual layout differs')
    expected[mask]=fused.to(expected.dtype)
    holder['pending']=dict(expected=expected,positions=positions,n=len(ids),consumed=0,language_calls=0,capture=capture,actual_embeddings=[],actual_positions=[])
    audit=dict(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,af+bf),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),vision_blocks=len(visual.blocks),single_image_grid=grid.tolist())
    out=dict(features=fused.detach().cpu(),audit=audit)
    if capture:out['captured']=dict(rgb_pixels=a.cpu(),thermal_pixels=b.cpu(),rgb_features=af.cpu(),thermal_features=bf.cpu(),fused=fused.cpu(),expected=expected.cpu(),positions=positions.cpu(),input_ids=ids.cpu())
    return out

def worker_finish(model,abort=False):
    state=model._pr1_rgbt_state.pop('pending',None)
    if abort:return dict(cleared=True)
    if not state or state['consumed']!=state['n'] or state['language_calls']<1:raise ValueError('Actual language did not consume complete fused prompt')
    out=dict(actual_language_inputs_exact=True,nonimage_slots_native=True,native_mrope_positions_exact=True,prefill_tokens=state['n'],native_language_prefill_calls=state['language_calls'])
    if state['capture']:out['captured']=dict(actual_embeddings=torch.cat(state['actual_embeddings']),actual_positions=torch.cat(state['actual_positions'],dim=-1))
    return out

def worker_model_call(worker,func):
    # vLLM0.10.2 LLM.apply_model still references the old V0 model_executor;
    # its public collective_rpc works with the original V1 engine as well.
    import cloudpickle
    # UtilityResult's generic nested dict values lose Tensor type annotations.
    # Return explicit bytes, then restore the exact CPU tensors on the client.
    return cloudpickle.dumps(func(worker.model_runner.model))

class Runtime:
    def __init__(self,device):
        import importlib.metadata
        from transformers import AutoProcessor
        from vllm import LLM,SamplingParams
        self.device=str(device);torch.cuda.set_device(torch.device(device));torch.set_num_threads(4)
        if torch.device(device).index not in (None,0):raise ValueError('One visible logical GPU0 required')
        if importlib.metadata.version('vllm')!='0.10.2':raise ValueError('Original vLLM0.10.2 required')
        self.processor=native_processor()
        # Keep original auto/unquantized engine and memory0.7. Prefix reuse is
        # disabled solely to audit each paired request's complete native prefill.
        self.engine=LLM(model=str(ROOT/'checkpoints/pr1-grounding'),gpu_memory_utilization=.7,enable_prefix_caching=False)
        self.sampling=SamplingParams(temperature=0,repetition_penalty=1.05,max_tokens=512,skip_special_tokens=False)
        values=self.apply_model(worker_initialize)
        if len(values)!=1:raise ValueError('One frozen executor required')
        self.loading=values[0];self.capture=False;self.captured=None;self.lock=threading.Lock()
    def apply_model(self,func):
        import cloudpickle
        # Native WorkerWrapper.run_method explicitly accepts serialized callable
        # bytes; the V1 IPC schema does not directly encode functools.partial.
        values=self.engine.collective_rpc(cloudpickle.dumps(partial(worker_model_call,func=func)))
        return [cloudpickle.loads(value) for value in values]
    def inputs(self,image,expression):
        from qwen_vl_utils import process_vision_info
        messages=[dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=build_prompt(expression))])]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        images,_=process_vision_info(messages)
        probe=self.processor(text=[prompt],images=images,padding=True,return_tensors='pt')
        return prompt,images[0],probe
    def generated(self,prompt,data,w,h):
        outputs=self.engine.generate([dict(prompt=prompt,multi_modal_data=dict(image=data))],sampling_params=self.sampling,use_tqdm=False)
        answer=outputs[0].outputs[0]
        return dict(response=answer.text,response_token_ids=list(answer.token_ids),finish_reason=answer.finish_reason,**parse_response(answer.text,w,h))
    def native(self,path,expression):
        with Image.open(path) as source:image=source.convert('RGB')
        prompt,processed,_=self.inputs(image,expression)
        return self.generated(prompt,processed,*image.size)
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent/reentrant PR1 request forbidden')
        pending=False
        try:
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired uint8 repeat3 T required')
            prompt,_,a=self.inputs(image,expression);tp,_,b=self.inputs(Image.fromarray(thermal),expression)
            if prompt!=tp or any(not torch.equal(a[k],b[k]) for k in ['input_ids','attention_mask','image_grid_thw']):raise ValueError('Paired native geometry/tokenization differs')
            encoded=self.apply_model(partial(worker_encode,a=a['pixel_values'],b=b['pixel_values'],grid=a['image_grid_thw'],ids=a['input_ids'],capture=self.capture))
            if len(encoded)!=1:raise ValueError('Multiple model executors')
            pending=True;encoded=encoded[0]
            result=self.generated(prompt,dict(image_embeds=encoded['features'],image_grid_thw=a['image_grid_thw']),w,h)
            audited=self.apply_model(worker_finish)[0];pending=False
            if self.capture:self.captured=encoded['captured']|audited.pop('captured')|dict(native_rgb_pixels=a['pixel_values'],native_thermal_pixels=b['pixel_values'],grid=a['image_grid_thw'])
            audit=encoded['audit']|audited
            return dict(**result,width=w,height=h,input_phrase=expression,task_prompt=build_prompt(expression),prompt=prompt,image_grid_thw=a['image_grid_thw'].tolist(),input_tokens=int(a['input_ids'].shape[1]),output_tokens=len(result['response_token_ids']),fusion_audit=audit)
        finally:
            if pending:self.apply_model(partial(worker_finish,abort=True))
            self.lock.release()
