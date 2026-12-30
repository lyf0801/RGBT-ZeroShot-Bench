"""Frozen native LocateAnything projected RGB+T sum; preserve current worker REC."""
import ast,hashlib,threading
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from evaluate_locateanything import Runtime as Original,author_worker_ast,verify_loaded_shapes,PROMPT
ROOT=Path(__file__).resolve().parents[1]
def raw_sum(a,b):
    if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired feature shape/dtype/device differ')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual feature values')
    value=a+b
    if not torch.isfinite(value).all():raise ValueError('Nonfinite feature sum')
    return value

def set_method(obj,name,fn,restores):
    previous=obj.__dict__.get(name);present=name in obj.__dict__
    setattr(obj,name,fn);restores.append((obj,name,present,previous))

class Runtime(Original):
    def __init__(self,checkpoint=None,device='cuda:0'):
        from transformers import AutoModel,AutoTokenizer,AutoProcessor
        import re
        checkpoint=Path(checkpoint or ROOT/'checkpoints/locateanything-3b')
        if not str(device).startswith('cuda'):raise ValueError('CUDA device required')
        torch.cuda.set_device(torch.device(device));torch.set_num_threads(4)
        loading={}
        class CheckedAutoModel:
            @staticmethod
            def from_pretrained(*args,**kwargs):
                model,info=AutoModel.from_pretrained(*args,**kwargs,output_loading_info=True)
                loading.update(info)
                bad={k:v for k,v in info.items() if v}
                if bad:raise ValueError('Official checkpoint load differs: '+str(bad))
                return model
        ns=dict(torch=torch,re=re,Image=Image,AutoModel=CheckedAutoModel,AutoTokenizer=AutoTokenizer,AutoProcessor=AutoProcessor)
        node=author_worker_ast(checkpoint)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(checkpoint/'README.md'),'exec'),ns)
        self.worker=ns['LocateAnythingWorker'](str(checkpoint),device=device,dtype=torch.bfloat16)
        self.worker.model.requires_grad_(False);self.torch=torch
        self.loading=dict(shape_key_audit=verify_loaded_shapes(self.worker.model,checkpoint),loading_info=loading)
        self.model=self.worker.model;self.lock=threading.Lock();self.capture=False;self.last_capture=None
        print('LocateAnything native strict checkpoint load passed; all parameters frozen',flush=True)

    def prepare(self,image,expression):
        question=PROMPT.format(expression=expression)
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':question}]}]
        processor=self.worker.processor
        prompt=processor.py_apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        images,videos=processor.process_vision_info(messages)
        inputs=processor(text=[prompt],images=images,videos=videos,return_tensors='pt').to(self.worker.device)
        return inputs,prompt

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression,seed):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent use of native RGB-T runtime')
        restores=[];handles=[]
        try:
            thermal=np.asarray(thermal)
            if thermal.ndim!=3 or thermal.shape[2]!=3 or thermal.dtype!=np.uint8 or not np.array_equal(thermal[...,0],thermal[...,1]) or not np.array_equal(thermal[...,0],thermal[...,2]):raise ValueError('Stored T first channel must repeat three times')
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            t_image=Image.fromarray(thermal)
            if image.size!=t_image.size:raise ValueError('Paired original dimensions differ')
            rgb,prompt=self.prepare(image,expression);tin,tprompt=self.prepare(t_image,expression)
            if prompt!=tprompt or set(rgb)!=set(tin):raise ValueError('Paired prompt/processor keys differ')
            for key in rgb:
                if key=='pixel_values':continue
                a,b=rgb[key],tin[key]
                if torch.is_tensor(a):equal=torch.equal(a,b)
                else:equal=np.array_equal(a,b)
                if not equal:raise ValueError('Paired grids/text/masks differ: '+key)
            rgb_pixels=rgb['pixel_values'].to(self.worker.dtype);t_pixels=tin['pixel_values'].to(self.worker.dtype)
            if rgb_pixels.shape!=t_pixels.shape:raise ValueError('Paired native pixel shapes differ')
            model=self.model;language=model.language_model.model
            native_extract=model.extract_feature;native_project=model.mlp1.forward;native_image=language.image_processing
            state={};audit=dict(vision_rgb_calls=0,vision_thermal_calls=0,projection_rgb_calls=0,projection_thermal_calls=0,image_scatter_calls=0,first_decoder_layer_checks=0,
                               raw_sum_exact=False,native_text_and_geometry_exact=True,actual_language_image_and_text_slots_exact=False)
            def extract(*args,**kwargs):
                pixels=kwargs.get('pixel_values',args[0] if args else None)
                if not torch.equal(pixels,rgb_pixels):raise ValueError('Actual native RGB input differs')
                audit['vision_rgb_calls']+=1
                return native_extract(*args,**kwargs)
            def project(value):
                audit['projection_rgb_calls']+=1;fr=native_project(value)
                grid=tin['image_grid_hws']
                # Match the original generate conversion before its extract_feature call.
                if isinstance(grid,np.ndarray):grid=torch.from_numpy(grid).to(t_pixels.device,dtype=torch.int32)
                ft_native=native_extract(t_pixels,grid);audit['vision_thermal_calls']+=1
                if not isinstance(ft_native,(list,tuple)) or not ft_native:raise ValueError('Native per-image MoonViT feature list required')
                ft=native_project(torch.cat(ft_native,dim=0));audit['projection_thermal_calls']+=1
                fused=raw_sum(fr,ft);audit['raw_sum_exact']=torch.equal(fused,fr+ft)
                audit['projected_shape']=list(fused.shape);audit['pixel_shape']=list(rgb_pixels.shape)
                state['fused']=fused
                if self.capture:state.update(rgb_projected=fr.clone(),t_projected=ft.clone(),rgb_pixels=rgb_pixels.clone(),t_pixels=t_pixels.clone())
                return fused
            def image_processing(input_ids,visual_features,image_token_index):
                out=native_image(input_ids,visual_features,image_token_index)
                if visual_features is None:return out
                if not torch.equal(visual_features,state['fused']):raise ValueError('Actual language visual consumer differs')
                expected=language.get_input_embeddings()(input_ids).clone();selected=input_ids==image_token_index
                if int(selected.sum())!=state['fused'].shape[0]:raise ValueError('Native image-slot count differs')
                expected[selected]=state['fused'].reshape(-1,expected.shape[-1]).to(expected.device)
                if not torch.equal(out,expected):raise ValueError('Native image/text embedding scatter differs')
                state['scatter']=out;state['prefill_ids']=input_ids.clone();audit['image_scatter_calls']+=1
                audit['actual_language_image_and_text_slots_exact']=True
                return out
            def actual_decoder(module,args,kwargs):
                if audit['first_decoder_layer_checks']:return
                hidden=kwargs.get('hidden_states',args[0] if args else None)
                if 'scatter' not in state or not torch.equal(hidden,state['scatter']):raise ValueError('Actual decoder embedding input differs')
                audit['first_decoder_layer_checks']+=1
                if self.capture:
                    state['position_ids']=kwargs['position_ids'].clone()
                    mask=kwargs.get('attention_mask');state['attention_mask']=mask.clone() if torch.is_tensor(mask) else mask
                del state['scatter']
            set_method(model,'extract_feature',extract,restores);set_method(model.mlp1,'forward',project,restores);set_method(language,'image_processing',image_processing,restores)
            handles.append(language.layers[0].register_forward_pre_hook(actual_decoder,with_kwargs=True))
            result=Original.__call__(self,rgb_path,expression,'rgb',seed)
            for key in ['vision_rgb_calls','vision_thermal_calls','projection_rgb_calls','projection_thermal_calls','image_scatter_calls','first_decoder_layer_checks']:
                if audit[key]!=1:raise ValueError('Native fusion call count differs: '+key)
            if not audit['raw_sum_exact'] or not audit['actual_language_image_and_text_slots_exact']:raise ValueError('Missing native fusion checks')
            self.last_fusion_audit=audit
            self.last_capture=state if self.capture else None
            result.update(fusion_audit=audit,rgb_pixels_sha256=result.pop('input_pixels_sha256'),thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest())
            return result
        finally:
            for h in handles:h.remove()
            for obj,name,present,previous in reversed(restores):
                if present:setattr(obj,name,previous)
                else:delattr(obj,name)
            self.lock.release()
