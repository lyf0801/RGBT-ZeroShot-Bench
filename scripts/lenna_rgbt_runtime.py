"""Current native Lenna workflow with frozen CLIP and detector feature sums."""
from pathlib import Path
import threading,tempfile
import numpy as np
from PIL import Image
import cv2,torch
from lenna_runtime_zenith import Runtime as NativeRuntime
ROOT=Path(__file__).resolve().parents[1]

def raw_sum(a,b):
    if (a.shape,a.dtype,a.device)!=(b.shape,b.dtype,b.device):raise ValueError('Paired native visual layouts differ')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite visual features')
    fused=a+b
    if not torch.isfinite(fused).all():raise ValueError('Nonfinite fusion')
    return fused

def build_prompt(expression):
    from model.llava import conversation as convlib
    from utils.utils import DEFAULT_IMAGE_TOKEN,DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN
    conv=convlib.conv_templates['llava_v1'].copy();conv.messages=[]
    text=DEFAULT_IMAGE_TOKEN+'\n'+f'Please detect the {expression} in this image.'
    text=text.replace(DEFAULT_IMAGE_TOKEN,DEFAULT_IM_START_TOKEN+DEFAULT_IMAGE_TOKEN+DEFAULT_IM_END_TOKEN)
    conv.append_message(conv.roles[0],text);conv.append_message(conv.roles[1],'')
    return conv.get_prompt()

class Runtime(NativeRuntime):
    def __init__(self,device='cuda:0'):
        super().__init__(ROOT/'checkpoints/lenna-7b',device,ROOT)
        self.model.eval().requires_grad_(False)
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
        self.tmp=ROOT.parents[1]/'.tmp/lenna_rgbt';self.tmp.mkdir(parents=True,exist_ok=True)
    @torch.inference_mode()
    def native(self,path,expression):return super().__call__(path,expression)
    @torch.inference_mode()
    def prepare(self,path,expression):
        from utils.create_test_annfile_mmdet import load_as_mmdet
        from model.llava.mm_utils import tokenizer_image_token
        image=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        clip=self.processor.preprocess(image,return_tensors='pt')['pixel_values'].to(self.device).float()
        target=load_as_mmdet(str(path),caption=expression)
        batch=dict(inputs=target['inputs'].unsqueeze(0).to(self.device),data_samples=[target['data_samples']])
        self.model.data_preprocessor.to(self.device)
        dino=self.model.data_preprocessor(batch)
        ids=tokenizer_image_token(build_prompt(expression),self.tokenizer,return_tensors='pt').unsqueeze(0).to(self.device)
        return clip,dino,ids
    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        with Image.open(rgb_path) as im:w,h=im.size
        if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or not all(np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original repeat3 thermal required')
        if not self.lock.acquire(False):raise RuntimeError('Concurrent/reentrant Lenna request forbidden')
        model=self.model;language=model.model;detector=language.visual_model
        saved=[];handles=[]
        def patch(obj,name,value):
            saved.append((obj,name,name in obj.__dict__,obj.__dict__.get(name)));setattr(obj,name,value)
        try:
            if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Frozen eval model required')
            with tempfile.TemporaryDirectory(dir=self.tmp,prefix='request_') as folder:
                tpath=Path(folder)/'thermal.png';Image.fromarray(thermal).save(tpath)
                ca,da,ids=self.prepare(rgb_path,expression);cb,db,tids=self.prepare(tpath,expression)
                if not torch.equal(ids,tids) or ca.shape!=cb.shape or da['inputs'].shape!=db['inputs'].shape:raise ValueError('Native paired layouts differ')
                for k in ['ori_shape','img_shape','batch_input_shape','pad_shape','scale_factor']:
                    if da['data_samples'][0].metainfo.get(k)!=db['data_samples'][0].metainfo.get(k):raise ValueError('Paired detector geometry differs: '+k)
                audit=dict(clip_rgb_calls=0,clip_thermal_calls=0,clip_fusion_calls=0,detector_rgb_calls=0,detector_thermal_calls=0,detector_fusion_calls=0,language_prefill_calls=0,detector_consumer_calls=0)
                state={};native_encode=model.encode_images;native_extract=detector.extract_feat;native_transform=detector.forward_transformer
                def encode(images):
                    if not torch.equal(images,ca):raise ValueError('Native RGB CLIP pixels/calls differ')
                    a=native_encode(images);b=native_encode(cb);f=raw_sum(a,b);state['clip_fused']=f
                    audit.update(clip_rgb_calls=audit['clip_rgb_calls']+1,clip_thermal_calls=audit['clip_thermal_calls']+1,clip_fusion_calls=audit['clip_fusion_calls']+1,clip_raw_sum_exact=torch.equal(f,a+b),clip_shape=list(f.shape),clip_dtype=str(f.dtype))
                    if self.capture:state.update(clip_rgb=a.clone(),clip_thermal=b.clone())
                    return f
                def extract(inputs):
                    if audit['detector_fusion_calls'] or not torch.equal(inputs,da['inputs']):raise ValueError('Native RGB detector pixels/calls differ')
                    a=native_extract(inputs);b=native_extract(db['inputs'])
                    if len(a)!=len(b):raise ValueError('Paired feature levels differ')
                    f=tuple(raw_sum(x,y) for x,y in zip(a,b));state['detector_fused']=f
                    audit.update(detector_rgb_calls=1,detector_thermal_calls=1,detector_fusion_calls=1,detector_raw_sum_exact=all(torch.equal(x+y,z) for x,y,z in zip(a,b,f)),detector_feature_shapes=[list(x.shape) for x in f])
                    if self.capture:state.update(detector_rgb=tuple(x.clone() for x in a),detector_thermal=tuple(x.clone() for x in b))
                    return f
                def transform(features,*args,**kwargs):
                    audit['detector_consumer_calls']+=1
                    audit['actual_detector_features_exact']=len(features)==len(state['detector_fused']) and all(torch.equal(x,y) for x,y in zip(features,state['detector_fused']))
                    if not audit['actual_detector_features_exact']:raise ValueError('Actual detector features differ')
                    if self.capture:state['detector_transformer_features']=features
                    return native_transform(features,*args,**kwargs)
                def lm(module,args,kwargs):
                    hidden=kwargs.get('inputs_embeds')
                    if hidden is None or hidden.shape[1]==1:return
                    audit['language_prefill_calls']+=1
                    current_ids=state['current_ids'];index=torch.where(current_ids[0]==-200)[0]
                    if index.numel()!=1:raise ValueError('Expected one native image token')
                    i=int(index[0]);f=state['clip_fused'];expected=torch.cat([language.embed_tokens(current_ids[:,:i]),f,language.embed_tokens(current_ids[:,i+1:])],dim=1)
                    audit['actual_language_features_text_exact']=torch.equal(hidden,expected)
                    if not audit['actual_language_features_text_exact']:raise ValueError('Actual language image/text embeddings differ')
                    if self.capture and 'actual_language_inputs' not in state:state['actual_language_inputs']=hidden.clone()
                native_forward=model.forward
                def forward(*args,**kwargs):
                    state['current_ids']=kwargs.get('input_ids',args[0] if args else None)
                    return native_forward(*args,**kwargs)
                patch(model,'forward',forward)
                patch(model,'encode_images',encode);patch(detector,'extract_feat',extract);patch(detector,'forward_transformer',transform)
                native_language=language.forward
                def language_forward(*args,**kwargs):
                    lm(language,args,kwargs)
                    return native_language(*args,**kwargs)
                patch(language,'forward',language_forward)
                result=super().__call__(rgb_path,expression)
                for k in ['clip_rgb_calls','clip_thermal_calls','clip_fusion_calls','language_prefill_calls']:
                    if audit[k]<1 or audit[k]!=audit['clip_fusion_calls']:raise ValueError('Native CLIP/LLM repeated full-prefill count differs: '+str(audit))
                detection_used=result.get('parse_error') is None or 'selected_index' in result
                if detection_used and any(audit[k]!=1 for k in ['detector_rgb_calls','detector_thermal_calls','detector_fusion_calls','detector_consumer_calls']):raise ValueError('Native detection call count differs: '+str(audit))
                if not detection_used and any(audit[k] for k in ['detector_rgb_calls','detector_thermal_calls','detector_fusion_calls','detector_consumer_calls']):raise ValueError('Native DET rejection should skip detection branch')
                audit['native_det_branch_used']=detection_used
                if result['prompt']!=build_prompt(expression):raise ValueError('Original conversation changed')
                self.last_fusion_audit=audit
                if self.capture:state.update(clip_input=ca,thermal_clip_input=cb,detector_input=da['inputs'],thermal_detector_input=db['inputs'],input_ids=ids);self.captured=state
                return dict(**result,input_phrase=expression,fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            for obj,name,had,value in reversed(saved):
                if had:setattr(obj,name,value)
                else:delattr(obj,name)
            self.lock.release()
