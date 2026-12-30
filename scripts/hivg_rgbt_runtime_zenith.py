"""HiVG RGB+T raw image-prefix sum BEFORE its first cross-modal bridge."""
import sys,threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from evaluate_hivg_thermal_zenith import prep,args_for,WEIGHT,HVG


def prepare_phrase(expression):return str(expression).replace('\n',' ').strip()

def raw_sum(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired image-prefix shape/dtype/device differs')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite native image prefix')
    fused=a+b
    if not torch.isfinite(fused).all():raise ValueError('Nonfinite RGB+T sum')
    return fused


def validate_pair(path,thermal):
    with Image.open(path) as im:w,h=im.size
    if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3):raise ValueError('Original RGB/T uint8 geometry differs')
    if not(np.array_equal(thermal[:,:,0],thermal[:,:,1]) and np.array_equal(thermal[:,:,0],thermal[:,:,2])):
        raise ValueError('Thermal channels must repeat stored first channel')


def decode_box(raw,w,h,scale,left,top):
    if len(raw)!=4 or not np.isfinite(raw).all():return None
    cx,cy,bw,bh=map(float,raw)
    q=[(cx-bw/2)*224,(cy-bh/2)*224,(cx+bw/2)*224,(cy+bh/2)*224]
    p=[(q[0]-left)/scale,(q[1]-top)/scale,(q[2]-left)/scale,(q[3]-top)/scale]
    return [max(0,min(w,p[0])),max(0,min(h,p[1])),max(0,min(w,p[2])),max(0,min(h,p[3]))]


class Runtime:
    def __init__(self,device='cuda:0'):
        sys.path.insert(0,str(HVG))
        from models import build_model
        from utils.misc import NestedTensor
        self.NestedTensor=NestedTensor;self.device=torch.device(device);torch.cuda.set_device(self.device)
        self.model=build_model(args_for(None))
        ck=torch.load(WEIGHT,map_location='cpu');missing,unexpected=self.model.load_state_dict(ck.get('model',ck),strict=False)
        allowed={'ml_text_feat_perceiver.weight','ml_text_feat_perceiver.bias'}|{
            f'clip.base_model.model.vision_model.encoder.layers.{i}.{k}' for i in (4,10,16,22)
            for k in ('cross_gate.weight','cross_gate.bias','cross_adaptive_weights.0.weight')}
        if set(missing)!=allowed or unexpected!=['clip.base_model.model.text_model.embeddings.position_ids']:
            raise ValueError('HiVG checkpoint loading differs from native inactive allowlist: '+str((missing,unexpected)))
        self.loading=dict(missing=missing,unexpected=unexpected,epoch=ck.get('epoch'),
            reason='native disabled adaptive-weight modules and never-called perceiver missing; generated position_ids buffer extra; same as existing RGB/T')
        self.model.to(self.device).eval().requires_grad_(False)
        self.vision=self.model.clip.vision_model
        if self.model.adapt_layer!=[4,10,16,22] or self.model.extract_vision_layer!=[6,12,18,24]:raise ValueError('Unexpected HiVG bridge/multilevel layout')
        if any(i<=4 for i in self.model.extract_vision_layer):raise ValueError('Unfused early feature bypass detected')
        self.guards=[]
        def forbid(module,inputs):raise RuntimeError('Native unloaded/inactive branch unexpectedly called')
        for name,module in self.model.named_modules():
            if name=='ml_text_feat_perceiver' or name.endswith('cross_gate') or 'cross_adaptive_weights.' in name:
                self.guards.append(module.register_forward_pre_hook(forbid))
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()

    def prefix(self,pixels):
        hidden=self.vision.pre_layrnorm(self.vision.embeddings(pixels))
        for i in range(4):
            # These four native layers contain no text bridge. Passing None
            # explicitly demonstrates that no text feature is encoded in T.
            hidden=self.vision.encoder.layers[i](hidden,i,self.model.adapt_layer,None,None,None,output_attentions=True)[0]
        return hidden

    def frame(self,path):
        with Image.open(path) as im:image=im.convert('RGB');w,h=im.size
        pixels,mask,scale,left,top=prep(image)
        return pixels.to(self.device),mask.to(self.device),dict(width=w,height=h,scale=scale,left=left,top=top)

    def result(self,output,geometry,expression):
        raw=[float(x) for x in output[0][0].detach().cpu()]
        return dict(raw_cxcywh=raw,pred_xyxy=decode_box(raw,geometry['width'],geometry['height'],geometry['scale'],geometry['left'],geometry['top']),
            **geometry,input_phrase=prepare_phrase(expression),score=1.)

    @torch.inference_mode()
    def native(self,path,expression):
        pixels,mask,geometry=self.frame(path)
        output=self.model(self.NestedTensor(pixels,mask),[prepare_phrase(expression)])
        return self.result(output,geometry,expression)

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        validate_pair(rgb_path,thermal)
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent HiVG requests unsupported')
        handles=[]
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):raise ValueError('Frozen eval weights required')
            pixels,mask,geometry=self.frame(rgb_path)
            tp,tm,scale,left,top=prep(Image.fromarray(thermal));tp=tp.to(self.device);tm=tm.to(self.device)
            if not torch.equal(mask,tm) or (scale,left,top)!=(geometry['scale'],geometry['left'],geometry['top']):raise ValueError('Native paired resize/padding differs')
            t_prefix=self.prefix(tp)
            state={};audit=dict(rgb_prefix_calls=0,thermal_prefix_calls=1,fusion_calls=0,text_encoder_calls=0,
                bridge_calls=0,multilevel_consumer_calls=0,vl_consumer_calls=0,boundary='before vision encoder layer4 (zero based)',native_positions_equal=True)
            def before_first_layer(module,args,kwargs):
                rgb_prefix=args[0] if args else kwargs['hidden_states']
                if audit['fusion_calls']:raise ValueError('Repeated RGB prefix fusion')
                fused=raw_sum(rgb_prefix,t_prefix);state['fused']=fused
                audit.update(rgb_prefix_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,rgb_prefix+t_prefix),feature_shape=list(fused.shape),feature_dtype=str(fused.dtype))
                if self.capture:state.update(rgb_pixels=pixels.detach().clone(),thermal_pixels=tp.detach().clone(),mask=mask.detach().clone(),
                    rgb_prefix=rgb_prefix.detach().clone(),thermal_prefix=t_prefix.detach().clone())
                if args:return (fused,)+args[1:],kwargs
                return args,dict(kwargs,hidden_states=fused)
            def text_call(module,args,kwargs):audit['text_encoder_calls']+=1
            def condition_text(module,args,output):state['condition_text']=output
            def bridge_input(module,args,kwargs):
                text=kwargs.get('text_states',args[1] if len(args)>1 else None)
                expected=state['condition_text'].permute(1,0,2)
                if not torch.equal(text,expected):raise ValueError('Original text bridge states differ')
                audit['bridge_calls']+=1
                if self.capture:
                    state.setdefault('bridge_text',[]).append(text.detach().clone())
                    hidden=kwargs.get('hidden_states',args[0] if args else None)
                    state.setdefault('bridge_visual',[]).append(hidden.detach().clone())
            def vision_output(module,args,output):
                selected=[output['hidden_states'][i] for i in self.model.extract_vision_layer]
                state['multilevel']=torch.cat(selected,dim=2)
                if self.capture:state['selected_levels']=[x.detach().clone() for x in selected]
            def multilevel_input(module,args):
                exact=torch.equal(args[0],state['multilevel'])
                if not exact:raise ValueError('Native selected multilevel consumer differs')
                audit.update(multilevel_consumer_calls=audit['multilevel_consumer_calls']+1,all_selected_levels_after_fusion=exact)
            def projected_visual(module,args,output):state['visual']=output
            def projected_text(module,args,output):state['text']=output
            def vl_input(module,args):
                expected=torch.cat([self.model.reg_token.weight.unsqueeze(0),state['visual'],state['text']],dim=1).permute(1,0,2)
                exact=torch.equal(args[0],expected)
                if not exact:raise ValueError('Actual VL source differs from native reg/visual/text assembly')
                audit.update(vl_consumer_calls=audit['vl_consumer_calls']+1,native_vl_assembly_exact=exact)
                if self.capture:state.update(vl_src=args[0].detach().clone(),vl_mask=args[1].detach().clone(),vl_pos=args[2].detach().clone())
            handles.append(self.vision.encoder.layers[4].register_forward_pre_hook(before_first_layer,with_kwargs=True))
            handles.append(self.model.clip.text_model.register_forward_pre_hook(text_call,with_kwargs=True))
            handles.append(self.model.condition_text_proj.register_forward_hook(condition_text))
            for i in self.model.adapt_layer:handles.append(self.vision.encoder.layers[i].cross_attn.register_forward_pre_hook(bridge_input,with_kwargs=True))
            handles.append(self.vision.register_forward_hook(vision_output))
            handles.append(self.model.ml_visual_projection.register_forward_pre_hook(multilevel_input))
            handles.append(self.model.visu_proj.register_forward_hook(projected_visual))
            handles.append(self.model.text_proj.register_forward_hook(projected_text))
            handles.append(self.model.vl_transformer.register_forward_pre_hook(vl_input))
            output=self.model(self.NestedTensor(pixels,mask),[prepare_phrase(expression)])
            counts=dict(rgb_prefix_calls=1,thermal_prefix_calls=1,fusion_calls=1,text_encoder_calls=1,bridge_calls=4,multilevel_consumer_calls=1,vl_consumer_calls=1)
            if any(audit[k]!=v for k,v in counts.items()):raise ValueError('Native fusion/consumer counts differ: '+str(audit))
            if self.capture:state['outputs']=[x.detach().clone() for x in output]
            self.last_fusion_audit=audit;self.captured=state if self.capture else None
            return dict(**self.result(output,geometry,expression),fusion_audit=audit)
        finally:
            for h in handles:h.remove()
            self.lock.release()
