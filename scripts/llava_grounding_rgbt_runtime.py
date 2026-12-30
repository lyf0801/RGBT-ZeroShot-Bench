"""LLaVA-Grounding frozen CLIP+ALL grounding-backbone raw A+B.

Reuse the CURRENT singlemodal initialization AST byte for byte. No installed
package, checkpoint or original evaluator is edited. All owned method overrides
are scoped to one request, including on exceptions.
"""
import ast
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
import math,os,sys,tempfile,threading
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
TASK='{expression} (with grounding)'
SOURCE_COMMIT='668b7cc3d536ee721d09d04eeff56f8221d72e62'
WEIGHT_REVISION='46a8a3859b436b98a0d39330b083fcfa36de279a'

def build_task(expression):return TASK.format(expression=str(expression).strip())

def decode_first(boxes,width,height):
    if not boxes or boxes[0] is None or not len(boxes[0]):return None
    box=list(map(float,boxes[0][0]));ratio=min(width,height)/max(width,height)
    if len(box)!=4:raise ValueError('Native box must contain four coordinates')
    if width>height:box[1]/=ratio;box[3]/=ratio
    elif height>width:box[0]/=ratio;box[2]/=ratio
    box=[box[0]*width,box[1]*height,box[2]*width,box[3]*height]
    return box if all(math.isfinite(v) for v in box) and box[2]>box[0] and box[3]>box[1] else None

def raw_sum(a,b):
    if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):raise ValueError('Expected tensor features')
    if (a.shape,a.dtype,a.device)!=(b.shape,b.dtype,b.device):raise ValueError('Paired feature shape/dtype/device mismatch')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite modality feature')
    c=a+b
    if not torch.isfinite(c).all():raise ValueError('Nonfinite fused feature')
    return c

@contextmanager
def scoped_method(obj,name,replacement):
    existed=name in obj.__dict__;old=obj.__dict__.get(name)
    setattr(obj,name,replacement)
    try:yield
    finally:
        if existed:setattr(obj,name,old)
        else:delattr(obj,name)

def build_native_backend():
    source=ROOT/'vendor/LLaVA-Grounding'
    sys.path[:0]=[str(source),str(source/'llava/model/openseed/body/encoder/ops')]
    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
    from llava.eval.LLaVA_G_Eval import Evaluator_MM
    old_init,old_load,old_parameters=CLIPVisionTower.__init__,CLIPVisionTower.load_model,Evaluator_MM.load_parameters
    path=ROOT/'scripts/evaluate_llava_grounding_thermal_zenith.py'
    tree=ast.parse(path.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    pending=next(n for n in main.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='pending')
    # Exact current native offline initialization, deterministic rotary buffers only,
    # strict learned checkpoint reload and official-demo preprocessing function.
    ns=dict(ROOT=ROOT,source=source,os=os,sys=sys,torch=torch,Path=Path,
            a=SimpleNamespace(model=ROOT/'checkpoints/llava-grounding-v0-7b',clip_model=ROOT/'checkpoints/clip-vit-large-patch14'))
    try:exec(compile(ast.Module(body=pending.body,type_ignores=[]),str(path),'exec'),ns)
    finally:
        CLIPVisionTower.__init__=old_init;CLIPVisionTower.load_model=old_load;Evaluator_MM.load_parameters=old_parameters
    return ns['backend']

class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=torch.device(device);torch.cuda.set_device(self.device)
        self.backend=build_native_backend();self.model=self.backend.model
        self.model.eval().requires_grad_(False)
        if next(self.model.parameters()).device!=self.device:raise ValueError('Native model not on requested device')
        self.capture=False;self.captured={};self.lock=threading.Lock()
        self.seg=self.model.seg_model.model
        self.temp_root=ROOT.parents[1]/'.tmp/llava_grounding_rgbt';self.temp_root.mkdir(parents=True,exist_ok=True)

    def mapped(self,path,phrase):
        with Image.open(path) as im:w,h=im.size
        conv=[dict(from_='human',value='<image> '+build_task(phrase)),dict(from_='gpt',value='Placeholder.')]
        conv=[{'from':v['from_'],'value':v['value']} for v in conv]
        item=dict(file_name=str(path),image_id=0,question_id=0,width=w,height=h,conversations=[[conv,None]],points=None)
        result=self.backend.data_mapper(item)[0]
        return {k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in result.items()}

    def prepare(self,rgb_path,thermal,phrase):
        if not isinstance(thermal,np.ndarray) or thermal.dtype!=np.uint8 or thermal.ndim!=3 or thermal.shape[-1]!=3:raise ValueError('Expected original uint8 repeat3 thermal')
        if not np.array_equal(thermal[...,0],thermal[...,1]) or not np.array_equal(thermal[...,0],thermal[...,2]):raise ValueError('Thermal channels differ')
        with Image.open(rgb_path) as im:
            if im.size!=(thermal.shape[1],thermal.shape[0]):raise ValueError('Paired original dimensions differ')
        state=np.random.get_state();a=self.mapped(rgb_path,phrase);after=np.random.get_state()
        try:
            np.random.set_state(state)
            with tempfile.TemporaryDirectory(dir=self.temp_root) as td:
                path=Path(td)/'thermal.png';Image.fromarray(thermal).save(path);b=self.mapped(path,phrase)
        finally:np.random.set_state(after)
        for key in ['input_ids','labels','padding_mask']:
            if not torch.equal(a[key],b[key]):raise ValueError('Paired text/geometry differs: '+key)
        for key in ['image','image_clip']:
            if a[key].shape!=b[key].shape:raise ValueError('Paired native pixel shape differs')
        return a,b

    def unpack(self,result,phrase,w,h):
        text,boxes,_,_=result
        raw=[None if b is None else b.detach().float().cpu().tolist() for b in boxes]
        return dict(response=text,raw_boxes=raw,pred_xyxy=decode_first(raw,w,h),prompt=build_task(phrase),input_phrase=str(phrase).strip(),width=w,height=h)

    @torch.inference_mode()
    def native(self,path,phrase):
        a=self.mapped(path,phrase)
        return self.unpack(self.backend.evaluate_sample([a]),phrase,a['width'],a['height'])

    def thermal_backbone_pixels(self,b):
        from detectron2.structures import ImageList
        x=(b['image'].to(self.seg.device)-self.seg.pixel_mean)/self.seg.pixel_std
        return ImageList.from_tensors([x],self.seg.size_divisibility).tensor

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,phrase):
        if not self.lock.acquire(False):raise RuntimeError('One request at a time')
        self.captured={};audit=dict(clip_rgb_calls=0,clip_thermal_calls=0,grounding_rgb_calls=0,grounding_thermal_calls=0,language_prefill_calls=0,grounding_consumer_calls=0,interactive_calls=0)
        self.last_fusion_audit=audit
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen model required')
            a,b=self.prepare(rgb_path,thermal,phrase);m=self.model;seg=self.seg
            encode=m.encode_images;backbone=seg.backbone.forward
            shared={}
            def fused_clip(images):
                audit['clip_rgb_calls']+=1;audit['clip_thermal_calls']+=1
                if not torch.equal(images,a['image_clip'].unsqueeze(0)):raise ValueError('Native RGB CLIP input differs')
                x=encode(images);y=encode(b['image_clip'].unsqueeze(0).to(images));z=raw_sum(x,y);shared['clip']=z
                audit['clip_raw_sum_exact']=torch.equal(z,x+y);audit['clip_feature_shape']=list(z.shape)
                if self.capture:self.captured.update(clip_rgb=x.clone(),clip_thermal=y.clone(),clip_fused=z.clone())
                return z
            def fused_backbone(images):
                audit['grounding_rgb_calls']+=1;audit['grounding_thermal_calls']+=1
                expected=(a['image'].to(seg.device)-seg.pixel_mean)/seg.pixel_std
                from detectron2.structures import ImageList
                expected=ImageList.from_tensors([expected],seg.size_divisibility).tensor
                if not torch.equal(images,expected):raise ValueError('Native grounding RGB pixels differ')
                x=backbone(images);y=backbone(self.thermal_backbone_pixels(b))
                if list(x)!=list(y):raise ValueError('Native grounding levels differ')
                z={k:raw_sum(x[k],y[k]) for k in x};shared['grounding']=z
                audit['grounding_raw_sum_exact']=all(torch.equal(z[k],x[k]+y[k]) for k in x)
                audit['grounding_feature_shapes']={k:list(v.shape) for k,v in z.items()}
                if self.capture:self.captured.update(grounding_rgb=x,grounding_thermal=y,grounding_fused=z)
                return z
            def language_hook(module,args,kwargs):
                if kwargs.get('inputs_embeds') is None:return
                audit['language_prefill_calls']+=1
                ids=a['input_ids'];pos=torch.where(ids==-200)[0]
                if len(pos)!=1:raise ValueError('Expected one native image placeholder')
                i=int(pos[0]);z=shared['clip'][0]
                # Native NoInter inserts image tokens and preserves ALL text embeds.
                expected=torch.cat([m.get_model().embed_tokens(ids[:i]),z,m.get_model().embed_tokens(ids[i+1:])]).unsqueeze(0)
                if not torch.equal(kwargs['inputs_embeds'],expected):raise ValueError('Native language prefill image/text differs')
                audit['actual_language_image_and_text_exact']=True
                if self.capture:self.captured['language_inputs_embeds']=kwargs['inputs_embeds'].clone()
            def segmentation_hook(module,args,kwargs):
                audit['grounding_consumer_calls']+=1
                features=args[0];expected=shared['grounding']
                if list(features)!=list(expected) or not all(torch.equal(features[k],expected[k]) for k in features):raise ValueError('Actual segmentation consumer differs')
                audit['actual_grounding_features_exact']=True
                if self.capture:self.captured['segmentation_consumed_features']={k:v.clone() for k,v in features.items()}
            def refuse_interactive(*args,**kwargs):
                audit['interactive_calls']+=1;raise ValueError('No point/box interaction in REC')
            with ExitStack() as stack:
                for obj,name,fn in [(m,'encode_images',fused_clip),(seg.backbone,'forward',fused_backbone),(m.interactive_model,'forward',refuse_interactive)]:stack.enter_context(scoped_method(obj,name,fn))
                for hook in [m.get_model().register_forward_pre_hook(language_hook,with_kwargs=True),seg.sem_seg_head.register_forward_pre_hook(segmentation_hook,with_kwargs=True)]:stack.callback(hook.remove)
                result=self.backend.evaluate_sample([a])
            if audit['clip_rgb_calls']!=1 or audit['clip_thermal_calls']!=1 or audit['language_prefill_calls']!=1:raise ValueError('Native CLIP/prefill counts differ')
            boxes=result[1];has_grounding=bool(boxes)
            if has_grounding:
                if any(audit[k]!=1 for k in ['grounding_rgb_calls','grounding_thermal_calls','grounding_consumer_calls']):raise ValueError('Native grounding counts differ')
            elif any(audit[k] for k in ['grounding_rgb_calls','grounding_thermal_calls','grounding_consumer_calls']):raise ValueError('Unexpected ungrounded path')
            audit['has_grounding_head_output']=has_grounding
            if self.capture:self.captured['mapped_pair']=(a,b)
            return self.unpack(result,phrase,a['width'],a['height'])|dict(fusion_audit=audit)
        finally:self.lock.release()
