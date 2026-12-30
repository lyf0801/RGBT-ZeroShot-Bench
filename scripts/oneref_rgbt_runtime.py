"""OneRef early image-only patch A+B before its original joint BEiT3 REC encoder."""
import threading,sys
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
from evaluate_oneref import preprocess,ns,WEIGHT,SPM,OREF

def prepare_phrase(expression):return str(expression).replace('\n',' ').strip().lower()
def raw_sum(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired image patch shape/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite image patch')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite fused image patch')
    return out

def decode(raw,width,height):
    if len(raw)!=4 or not np.isfinite(raw).all():return dict(pred_xyxy=None,parse_error='Nonfinite native REC vector')
    cx,cy,w,h=map(float,raw)
    box=[(cx-w/2)*384,(cy-h/2)*384,(cx+w/2)*384,(cy+h/2)*384]
    box=[max(0,min(384,x)) for x in box]
    scale=384/max(width,height);nw,nh=round(width*scale),round(height*scale)
    left=round((384-nw)/2-.1);top=round((384-nh)/2-.1)
    pred=[(box[0]-left)/scale,(box[1]-top)/scale,(box[2]-left)/scale,(box[3]-top)/scale]
    return dict(pred_xyxy=pred,parse_error=None)

@contextmanager
def scoped(obj,name,value):
    had=name in obj.__dict__;old=obj.__dict__.get(name);setattr(obj,name,value)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

class Runtime:
    def __init__(self,device='cuda:0'):
        self.device=torch.device(device);torch.cuda.set_device(self.device)
        sys.path.insert(0,str(OREF))
        import timm,models.OneRef_model
        from timm.models import create_model
        self.model=create_model('beit3_large_patch16_384_grounding',sys_args=ns(None),pretrained=False,drop_path_rate=0.0,vocab_size=64010,checkpoint_activations=None)
        ck=torch.load(WEIGHT,map_location='cpu');info=self.model.load_state_dict(ck.get('model',ck),strict=True)
        self.loading=dict(missing_keys=info.missing_keys,unexpected_keys=info.unexpected_keys,epoch=ck.get('epoch'))
        del ck
        self.model.to(self.device).eval().requires_grad_(False)
        if any(p.dtype!=torch.float32 for p in self.model.parameters()):raise ValueError('Original FP32 required')
        self.lock=threading.Lock();self.capture=False;self.captured={};self.last_fusion_audit={}
        self.guards=[]
        def forbid(module,args):raise RuntimeError('Inactive MLM/MIM/segmentation branch unexpectedly executed')
        for name in ['mlm_head','mim_head','seg_conv1']:
            if hasattr(self.model,name):self.guards.append(getattr(self.model,name).register_forward_pre_hook(forbid))

    def result(self,output,width,height,expression):
        raw=[float(v) for v in output[0][0].detach().cpu()]
        return dict(raw_cxcywh=raw,**decode(raw,width,height),width=width,height=height,
                    input_phrase=prepare_phrase(expression),task_prompt=None,score=1.)

    @torch.inference_mode()
    def native(self,image,expression):
        pixels,mask=preprocess(image)
        output=self.model(pixels.to(self.device),mask.to(self.device),[prepare_phrase(expression)])
        return self.result(output,*image.size,expression)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent RGB-T calls unsupported')
        handles=[]
        try:
            with Image.open(rgb_path) as im:image=im.convert('RGB')
            if thermal.dtype!=np.uint8 or thermal.shape!=(image.height,image.width,3):raise ValueError('Original paired uint8 shape differs')
            if not(np.array_equal(thermal[...,0],thermal[...,1]) and np.array_equal(thermal[...,0],thermal[...,2])):raise ValueError('T must repeat original first channel')
            rgb,mask=preprocess(image);t,tmask=preprocess(Image.fromarray(thermal))
            if not torch.equal(mask,tmask):raise ValueError('Paired native padding differs')
            rgb=rgb.to(self.device);t=t.to(self.device);mask=mask.to(self.device)
            vision=self.model.beit3.vision_embed;original=vision.proj.forward
            # Only the patch projection is image-dependent before first joint attention.
            # CLS and positional terms are kept once by the original native modules.
            b=original(t);observed={};audit={}
            def fuse(x):
                a=original(x);fused=raw_sum(a,b);observed.update(rgb=a,thermal=b,fused=fused)
                audit.update(raw_sum_exact=torch.equal(fused,a+b),rgb_patch_calls=1,thermal_patch_calls=1,patch_shape=list(fused.shape))
                return fused
            def checkvision(module,args,out):
                patches=observed['fused'].flatten(2).transpose(1,2)
                expected=torch.cat([vision.cls_token.expand(len(patches),-1,-1),patches],1)
                if not torch.equal(out,expected):raise ValueError('Native vision consumer differs')
                observed['visual_tokens']=out;audit.update(actual_vision_embedding_exact=True,single_cls_exact=True,visual_token_shape=list(out.shape))
            def checkencoder(module,args,kw):
                text,padding=self.model._get_text_token_and_padding_mask([prepare_phrase(expression)],self.device)
                if not torch.equal(observed['text_ids'],text):raise ValueError('Native text IDs differ')
                expected=torch.cat([observed['visual_tokens'],observed['text_embedding']],1)
                if not torch.equal(kw['token_embeddings'],expected):raise ValueError('Original joint encoder input differs')
                vlen=observed['visual_tokens'].shape[1];expected_mask=torch.cat([torch.zeros((1,vlen),device=self.device,dtype=torch.bool),padding],1)
                if kw['multiway_split_position']!=vlen or not torch.equal(kw['encoder_padding_mask'],expected_mask):raise ValueError('Native joint split/padding differs')
                observed.update(joint_input=expected,text_tokens=text,text_padding=padding,joint_padding=expected_mask)
                audit.update(actual_joint_encoder_inputs_exact=True,text_input_unchanged=True,joint_encoder_calls=audit.get('joint_encoder_calls',0)+1,multiway_split_position=vlen)
            def checktext(module,args,out):
                observed.update(text_ids=args[0],text_embedding=out);audit['text_embedding_calls']=audit.get('text_embedding_calls',0)+1
            handles=[vision.register_forward_hook(checkvision),self.model.beit3.text_embed.register_forward_hook(checktext),self.model.beit3.encoder.register_forward_pre_hook(checkencoder,with_kwargs=True)]
            with scoped(vision.proj,'forward',fuse):output=self.model(rgb,mask,[prepare_phrase(expression)])
            if audit.get('joint_encoder_calls')!=1 or audit.get('text_embedding_calls')!=1:raise ValueError('Expected one native joint encoding')
            audit.update(single_position_encoding=True,thermal_joint_encoder_calls=0)
            self.last_fusion_audit=audit
            if self.capture:self.captured=dict(**observed,rgb_pixels=rgb,thermal_pixels=t,padding_mask=mask)
            return dict(**self.result(output,*image.size,expression),fusion_audit=audit)
        finally:
            for h in handles:h.remove()
            self.lock.release()
