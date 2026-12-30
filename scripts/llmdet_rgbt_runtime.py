"""Current corrected LLMDet REC with all five native image levels raw A+B.

The original text/REC/forward path runs once. Only the pure-image input of its
first joint encoder is replaced; encoder and decoder update both modalities
normally. Original RGB/T code, environment, source and weights are untouched.
"""
from contextlib import ExitStack,contextmanager
from pathlib import Path
import threading
import numpy as np
import torch
from PIL import Image
from llmdet_rec_runtime import Runtime as Original,resize_official,select_rec,ROOT,OFFICIAL_COMMIT,SOURCE_SHA
WEIGHT_SHA='6799bea5a4fe67ddda9ba55cf46cff06ae82653f3415e2d7d08428e02f3a0766'
WEIGHT_REVISION='bec37f296f05b22f6c6b39bc05a6c611239f4e31'

def build_task(expression):
    text=str(expression)
    return text if text.endswith('.') else text+'. '

def raw_sum(a,b):
    if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):raise ValueError('Expected visual tensors')
    if (a.shape,a.dtype,a.device)!=(b.shape,b.dtype,b.device):raise ValueError('Visual shape/dtype/device mismatch')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite modality feature')
    z=a+b
    if not torch.isfinite(z).all():raise ValueError('Nonfinite fused visual feature')
    return z

@contextmanager
def scoped_method(obj,name,replacement):
    existed=name in obj.__dict__;previous=obj.__dict__.get(name)
    setattr(obj,name,replacement)
    try:yield
    finally:
        if existed:setattr(obj,name,previous)
        else:delattr(obj,name)

class Runtime(Original):
    def __init__(self,device='cuda:0'):
        torch.cuda.set_device(torch.device(device))
        super().__init__(ROOT/'checkpoints/llmdet_large',device)
        self.model.eval().requires_grad_(False)
        self.core=self.model.model
        if self.model.__class__.__name__!='MMGroundingDinoForObjectDetection' or self.core.config.num_feature_levels!=5:raise ValueError('Expected native Swin-L MMGroundingDINO five-level backend')
        self.lock=threading.Lock();self.capture=False;self.captured={}

    def prepare(self,rgb_path,thermal):
        if not isinstance(thermal,np.ndarray) or thermal.dtype!=np.uint8 or thermal.ndim!=3 or thermal.shape[-1]!=3:raise ValueError('Expected original uint8 repeat3 thermal')
        if not np.array_equal(thermal[...,0],thermal[...,1]) or not np.array_equal(thermal[...,0],thermal[...,2]):raise ValueError('Thermal channels must be identical')
        with Image.open(rgb_path) as image:rgb=image.convert('RGB')
        t=Image.fromarray(thermal)
        if rgb.size!=t.size:raise ValueError('Paired original sizes differ; no warp')
        def process(image):
            resized=resize_official(image)
            return self.processor.image_processor(images=resized,do_resize=False,return_tensors='pt').to(self.device)
        a,b=process(rgb),process(t)
        if a['pixel_values'].shape!=b['pixel_values'].shape or not torch.equal(a['pixel_mask'],b['pixel_mask']):raise ValueError('Paired native geometry/masks differ')
        return a,b

    def image_bundle(self,pixels,mask):
        """Exact pure-image operations preceding the native joint encoder."""
        m=self.core
        features,positions=m.backbone(pixels,mask)
        maps=[m.input_proj_vision[i](source) for i,(source,_) in enumerate(features)]
        masks=[valid for _,valid in features]
        original_levels=len(maps)
        for level in range(original_levels,m.config.num_feature_levels):
            source=m.input_proj_vision[level](features[-1][0] if level==original_levels else maps[-1])
            valid=torch.nn.functional.interpolate(mask[None].float(),size=source.shape[-2:]).to(torch.bool)[0]
            positions.append(m.backbone.position_embedding(source,valid).to(source.dtype));maps.append(source);masks.append(valid)
        shapes=[tuple(source.shape[-2:]) for source in maps]
        flattened=torch.cat([source.flatten(2).transpose(1,2) for source in maps],dim=1)
        flatmask=torch.cat([valid.flatten(1) for valid in masks],dim=1)
        flatpositions=torch.cat([pos.flatten(2).transpose(1,2)+m.level_embed[i].view(1,1,-1) for i,pos in enumerate(positions)],dim=1)
        spatial=torch.as_tensor(shapes,dtype=torch.long,device=pixels.device)
        starts=torch.cat([spatial.new_zeros((1,)),spatial.prod(1).cumsum(0)[:-1]])
        ratios=torch.stack([m.get_valid_ratio(valid) for valid in masks],dim=1).float()
        return dict(vision_features=flattened,vision_attention_mask=~flatmask,vision_position_embedding=flatpositions,spatial_shapes=spatial,spatial_shapes_list=shapes,level_start_index=starts,valid_ratios=ratios,maps=maps)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(False):raise RuntimeError('One LLMDet RGB-T request at a time')
        self.captured={};audit=dict(backbone_rgb_calls=0,backbone_thermal_calls=0,text_backbone_calls=0,text_projection_calls=0,joint_encoder_calls=0,actual_first_encoder_layer_calls=0,decoder_calls=0)
        self.last_fusion_audit=audit
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval model required')
            a,b=self.prepare(rgb_path,thermal);m=self.core;encode=m.encoder.forward;shared={}
            def backbone_pre(module,args):
                which='rgb' if not audit['backbone_rgb_calls'] else 'thermal'
                audit['backbone_'+which+'_calls']+=1
                ref=a if which=='rgb' else b
                if len(args)<2 or not torch.equal(args[0],ref['pixel_values']) or not torch.equal(args[1],ref['pixel_mask']):raise ValueError('Actual '+which+' backbone pixels/mask differ')
            def text_pre(module,args,kwargs):audit['text_backbone_calls']+=1
            def text_projected(module,args,output):
                audit['text_projection_calls']+=1;shared['text']=output
            def fused_encoder(*args,**kwargs):
                if args:raise ValueError('Expected native joint encoder keyword interface')
                audit['joint_encoder_calls']+=1
                thermal_bundle=self.image_bundle(b['pixel_values'],b['pixel_mask'])
                for key in ['vision_attention_mask','vision_position_embedding','spatial_shapes','level_start_index','valid_ratios']:
                    if not torch.equal(kwargs[key],thermal_bundle[key]):raise ValueError('Paired position/geometry differs: '+key)
                if kwargs['spatial_shapes_list']!=thermal_bundle['spatial_shapes_list']:raise ValueError('Paired feature-level layout differs')
                if not torch.equal(kwargs['text_features'],shared['text']):raise ValueError('Native text projection differs')
                rgb=kwargs['vision_features'];t=thermal_bundle['vision_features'];z=raw_sum(rgb,t)
                shared['fused']=z;shared['encoder_inputs']=dict(kwargs,vision_features=z)
                audit.update(raw_sum_exact=torch.equal(z,rgb+t),native_positions_and_masks_exact=True,native_text_projection_exact=True,
                             feature_shapes=[list(v.shape) for v in thermal_bundle['maps']],flattened_shape=list(z.shape))
                if self.capture:self.captured.update(rgb_features=rgb.clone(),thermal_features=t.clone(),fused_features=z.clone(),thermal_maps=[v.clone() for v in thermal_bundle['maps']],encoder_inputs={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in shared['encoder_inputs'].items()})
                outputs=encode(**shared['encoder_inputs']);shared['encoder_outputs']=outputs
                return outputs
            def first_layer(module,args,kwargs):
                audit['actual_first_encoder_layer_calls']+=1
                # Verify the actual first joint-layer boundary, not only wrapper args.
                vision=kwargs.get('vision_features',args[0] if args else None)
                text=kwargs.get('text_features')
                if not torch.equal(vision,shared['fused']) or not torch.equal(text,shared['text']):raise ValueError('Actual first joint encoder consumer differs')
                audit['actual_joint_layer_fused_vision_and_text_exact']=True
            def decoder_pre(module,args,kwargs):
                audit['decoder_calls']+=1;o=shared['encoder_outputs']
                if not torch.equal(kwargs['vision_encoder_hidden_states'],o.last_hidden_state_vision) or not torch.equal(kwargs['text_encoder_hidden_states'],o.last_hidden_state_text):raise ValueError('Decoder must consume BOTH jointly updated states')
                audit['decoder_uses_jointly_updated_vision_and_text']=True
                if self.capture:self.captured['decoder_inputs']={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in kwargs.items()}
            def output_hook(module,args,output):
                if self.capture:self.captured.update(logits=output.logits.clone(),pred_boxes=output.pred_boxes.clone())
            with ExitStack() as stack:
                stack.enter_context(scoped_method(m.encoder,'forward',fused_encoder))
                hooks=[m.backbone.register_forward_pre_hook(backbone_pre),m.text_backbone.register_forward_pre_hook(text_pre,with_kwargs=True),m.text_projection.register_forward_hook(text_projected),m.encoder.layers[0].register_forward_pre_hook(first_layer,with_kwargs=True),m.decoder.register_forward_pre_hook(decoder_pre,with_kwargs=True),self.model.register_forward_hook(output_hook)]
                for hook in hooks:stack.callback(hook.remove)
                result=Original.__call__(self,rgb_path,expression)
            if any(audit[k]!=1 for k in ['backbone_rgb_calls','backbone_thermal_calls','text_backbone_calls','text_projection_calls','joint_encoder_calls','actual_first_encoder_layer_calls','decoder_calls']):raise ValueError('Native branch call counts differ')
            if self.capture:self.captured['pixel_pair']=(a,b)
            w,h=result['original_size']
            return result|dict(width=w,height=h,input_phrase=str(expression),fusion_audit=audit)
        finally:self.lock.release()
