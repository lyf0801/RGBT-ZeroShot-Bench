"""Frozen ObjEmbed RGB+T: shared proposals, complete appearance A+B, native top1 REC."""
import copy,hashlib,json,os,threading
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from objembed_runtime import ObjEmbedRuntime,process_vision_info
from objembed_protocol import image_prompt,text_prompt,validate_selection
ROOT=Path(__file__).resolve().parents[1]
COMMIT='9df13ff912bbb21ced3dcf46ee32e236ce1ae105'
REVISION='18b9b26c6d93f94045d2acc4914d1e4e1ded2a0a'
PROPOSER_SHA='e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82'
class _BeforeLanguage(Exception):pass
@contextmanager
def temporary_method(obj,name,value):
    had=name in obj.__dict__;old=obj.__dict__.get(name)
    setattr(obj,name,value)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)
def raw_sum(a,b):
    if not isinstance(a,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Incompatible paired features')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite image feature')
    return a+b

def pixels_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class Runtime(ObjEmbedRuntime):
    def __init__(self,device,output):
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        super().__init__(ROOT/'checkpoints/objembed-4b',output,device)
        self.detector.requires_grad_(False);self.model.requires_grad_(False)
        self._lock=threading.Lock();self._thermal=None;self.debug=False;self.last_debug={};self.last_fusion_audit={};self.last_cache_hit=False
        self.loading=json.loads((output/'model_runtime.json').read_text())

    def prepare_image(self,image,boxes):
        messages=[{'role':'user','content':[{'type':'image','image':copy.deepcopy(image)},
                  {'type':'text','text':image_prompt(len(boxes),self.model.use_two_tokens)}]}]
        images,videos=process_vision_info(messages,image_patch_size=16)
        inputs=self.processor(text=[self.processor.apply_chat_template(messages,tokenize=False).strip()],
            images=images,videos=videos,return_tensors='pt',padding=True,do_resize=False).to(self.device)
        if int((inputs.input_ids==self.object_id).sum())!=2*len(boxes):raise ValueError('Native object token count differs')
        return inputs

    def native_image(self,inputs,image,boxes):
        return self.model(**inputs,bboxes=[torch.tensor(boxes,device=self.device,dtype=self.model.dtype)],
            ori_shapes=[image.size],bboxes_id=self.object_id,global_id=self.global_id,
            local_text_id=self.local_text_id,global_text_id=self.global_text_id)

    def shared_proposals(self,rgb,thermal):
        det=self.detector;neck=det.neck.forward;head=det.head_predict;parts={};calls={'rgb':0,'thermal':0,'head':0}
        def capture_head(features):
            parts['thermal']=features;calls['thermal']+=1
            raise _BeforeLanguage()
        with temporary_method(det,'head_predict',capture_head):
            try:det([thermal])
            except _BeforeLanguage:pass
        if calls['thermal']!=1:raise ValueError('Thermal proposer did not reach native head')
        def fuse_neck(*args,**kwargs):
            a=neck(*args,**kwargs);b=parts['thermal'];calls['rgb']+=1
            if len(a)!=3 or len(b)!=3:raise ValueError('Expected all three Base-Uni neck levels')
            fused=tuple(raw_sum(x,y) for x,y in zip(a,b));parts.update(rgb=a,fused=fused)
            return fused
        def check_head(features):
            if not all(torch.equal(x,y) for x,y in zip(features,parts['fused'])):raise ValueError('Proposer head did not receive A+B')
            calls['head']+=1
            return head(features)
        with temporary_method(det.neck,'forward',fuse_neck),temporary_method(det,'head_predict',check_head):
            result=det([rgb])[0]
        if calls!={'rgb':1,'thermal':1,'head':1}:raise ValueError('Unexpected proposer call counts')
        audit=dict(proposer_rgb_calls=1,proposer_thermal_calls=1,proposer_head_calls=1,
            proposer_raw_sum_exact=all(torch.equal(z,x+y) for x,y,z in zip(parts['rgb'],parts['thermal'],parts['fused'])),
            proposer_head_inputs_exact=True,proposer_shapes=[list(v.shape) for v in parts['fused']])
        if self.debug:self.last_debug['proposer']=parts
        return result['bboxes'].float().cpu().tolist(),audit

    def appearance(self,inputs,image,boxes,*,thermal_parts=None):
        core=self.model.model;original=core.get_image_features;pieces={};hooks=[];old_rope=core.rope_deltas
        def get_features(*a,**kw):
            main,deep=original(*a,**kw);pieces['main']=main;pieces['deep']=deep
            return main,deep
        def capture(name):
            def hook(module,args,out):pieces[name]=out
            return hook
        for name in ['image_pos_projector','object_vision_projector','object_pos_projector']:
            hooks.append(getattr(core,name).register_forward_hook(capture(name)))
        def before_language(module,args,kw):
            pieces['native_language_inputs']=kw['inputs_embeds'];pieces['native_deep_inputs']=kw['deepstack_visual_embeds']
            if thermal_parts is None:raise _BeforeLanguage()
            b=thermal_parts
            if len(pieces['main'])!=1 or len(pieces['deep'])!=3 or len(b['deep'])!=3:raise ValueError('Unexpected complete native Qwen3 visual layout')
            for name in ['image_pos_projector','object_pos_projector']:
                if not torch.equal(pieces[name],b[name]):raise ValueError('Shared proposal/image coordinates differ')
            main=raw_sum(pieces['main'][0],b['main'][0])+pieces['image_pos_projector']
            roi=raw_sum(pieces['object_vision_projector'],b['object_vision_projector'])+pieces['object_pos_projector']
            image_mask=inputs.input_ids.eq(core.config.image_token_id)
            object_mask=inputs.input_ids.eq(self.object_id)
            out=kw['inputs_embeds'].clone()
            if int(image_mask.sum())!=main.shape[0] or int(object_mask.sum())!=2*roi.shape[0]:raise ValueError('Native token placement differs')
            out[image_mask]=main.to(out.dtype)
            # Preserve native second quality/coordinate slot; replace appearance slot only.
            indexes=torch.nonzero(object_mask,as_tuple=False)[::2]
            out[indexes[:,0],indexes[:,1]]=roi.to(out.dtype)
            deep=[raw_sum(a,t) for a,t in zip(pieces['deep'],b['deep'])]
            unchanged=~image_mask;unchanged=unchanged.clone();unchanged[indexes[:,0],indexes[:,1]]=False
            if not torch.equal(out[unchanged],kw['inputs_embeds'][unchanged]):raise ValueError('Text/global/quality slot changed')
            pieces.update(fused_main=main,fused_roi=roi,fused_deep=deep,fused_inputs=out,
                preserved_tokens_exact=True,language_calls=pieces.get('language_calls',0)+1)
            return args,dict(kw,inputs_embeds=out,deepstack_visual_embeds=deep)
        hooks.append(core.language_model.register_forward_pre_hook(before_language,with_kwargs=True))
        try:
            with temporary_method(core,'get_image_features',get_features):
                if thermal_parts is None:
                    try:self.native_image(inputs,image,boxes)
                    except _BeforeLanguage:pass
                    if 'native_language_inputs' not in pieces:raise ValueError('Thermal did not reach language boundary')
                    core.rope_deltas=old_rope
                    return None,pieces
                pred=self.native_image(inputs,image,boxes)
                if pieces.get('language_calls')!=1:raise ValueError('Expected one original image-language forward')
                return pred,pieces
        finally:
            for hook in hooks:hook.remove()
            if thermal_parts is None:core.rope_deltas=old_rope

    def image_features(self,image,filename,source_path):
        if self._thermal is None:raise RuntimeError('RGB-T pair required')
        thermal=self._thermal
        if thermal.dtype!=np.uint8 or thermal.shape!=(image.height,image.width,3):raise ValueError('Original paired dimensions/uint8 required')
        if not (np.array_equal(thermal[...,0],thermal[...,1]) and np.array_equal(thermal[...,0],thermal[...,2])):raise ValueError('T must repeat channel0 three times')
        identity=dict(filename=filename,width=image.width,height=image.height,
            rgb_pixels_sha256=pixels_hash(np.asarray(image)),thermal_pixels_sha256=pixels_hash(thermal),
            fusion='complete proposer+image+ROI+DeepStack A+B; single native position/quality tokens',version=1)
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        cache=self.output/'image_embedding_cache'/f'{key}.pt'
        if cache.exists():
            saved=torch.load(cache,map_location='cpu',weights_only=True)
            if saved['identity']!=identity:raise ValueError('RGB-T cache identity differs')
            n=len(saved['boxes'])
            if saved['object_embeddings'].shape[0]!=n or saved['quality'].numel()!=n:raise ValueError('Invalid paired cache dimensions')
            self.last_cache_hit=True;self.last_fusion_audit=saved['fusion_audit'];return saved
        self.last_cache_hit=False;self.last_debug={};timage=Image.fromarray(thermal,'RGB')
        with torch.inference_mode():
            boxes,audit=self.shared_proposals(image,timage)
            if boxes:
                rgb_inputs=self.prepare_image(image,boxes);t_inputs=self.prepare_image(timage,boxes)
                for k in rgb_inputs:
                    if k!='pixel_values' and not torch.equal(rgb_inputs[k],t_inputs[k]):raise ValueError('Paired native token/grid mismatch '+k)
                if rgb_inputs.pixel_values.shape!=t_inputs.pixel_values.shape:raise ValueError('Paired native tensor shape mismatch')
                _,b=self.appearance(t_inputs,timage,boxes)
                pred,a=self.appearance(rgb_inputs,image,boxes,thermal_parts=b)
                audit.update(raw_sum_exact=torch.equal(a['fused_main'],a['main'][0]+b['main'][0]+a['image_pos_projector']) and torch.equal(a['fused_roi'],a['object_vision_projector']+b['object_vision_projector']+a['object_pos_projector']) and all(torch.equal(z,x+y) for x,y,z in zip(a['deep'],b['deep'],a['fused_deep'])),
                    actual_language_inputs_exact=True,preserved_text_global_quality_tokens=True,single_coordinate_encoding=True,
                    image_language_calls=1,thermal_language_calls=0,rgb_visual_calls=1,thermal_visual_calls=1,deepstack_levels=3,
                    main_shape=list(a['fused_main'].shape),roi_shape=list(a['fused_roi'].shape),deepstack_shapes=[list(v.shape) for v in a['fused_deep']])
                saved=dict(identity=identity,boxes=boxes,object_embeddings=pred['object_embeddings'].detach().cpu(),
                    quality=pred['objness'].sigmoid().float().detach().cpu(),input_shapes={k:list(v.shape) for k,v in rgb_inputs.items()},fusion_audit=audit)
                if self.debug:self.last_debug.update(rgb=a,thermal=b,rgb_inputs=rgb_inputs,thermal_inputs=t_inputs,boxes=boxes)
            else:
                audit.update(no_proposals=True)
                saved=dict(identity=identity,boxes=[],object_embeddings=torch.empty(0),quality=torch.empty(0),input_shapes={},fusion_audit=audit)
        cache.parent.mkdir(parents=True,exist_ok=True);temp=cache.with_name(cache.name+f'.{os.getpid()}.tmp')
        try:
            with temp.open('wb') as stream:torch.save(saved,stream);stream.flush();os.fsync(stream.fileno())
            os.replace(temp,cache)
        finally:temp.unlink(missing_ok=True)
        self.last_fusion_audit=audit;return saved

    def __call__(self,rgb_path,thermal,expression):
        with self._lock:
            self._thermal=thermal
            try:
                with Image.open(rgb_path) as im:image=im.convert('RGB')
                result=super().__call__(image,Path(rgb_path).name,expression,Path(rgb_path))
                return dict(**result,**validate_selection(result),width=image.width,height=image.height,
                    input_phrase=expression,task_prompt=text_prompt(expression),fusion_audit=self.last_fusion_audit)
            finally:self._thermal=None
