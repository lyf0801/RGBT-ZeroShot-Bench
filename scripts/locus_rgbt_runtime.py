"""LOCUS native draft-and-verify with complete frozen Qwen3VL RGB+T visual bundle."""
from pathlib import Path
import copy,threading
import numpy as np
from PIL import Image
import torch
from safetensors import safe_open
from locus.hub import from_pretrained,ground
from locus.models.backbone import adapters
from evaluate_locus_zenith import parse_result
ROOT=Path(__file__).resolve().parents[1]
def raw_sum(a,b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):raise TypeError('Tensor features required')
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:raise ValueError('Paired visual layout/dtype/device differs')
    if not a.is_floating_point() or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid visual features')
    out=a+b
    if not torch.isfinite(out).all():raise ValueError('Nonfinite raw sum')
    return out

def install(obj,name,value,restores):
    restores.append((obj,name,name in obj.__dict__,obj.__dict__.get(name)));setattr(obj,name,value)

class Runtime:
    def __init__(self,device='cuda:0'):
        torch.cuda.set_device(torch.device(device));torch.set_num_threads(4)
        self.device=str(device);adapters.BACKBONES['qwen3-vl-2b']=str(ROOT/'checkpoints/locus-qwen3vl-2b-base')
        # The author's exact constructor/override loader, with extra observable HF loading diagnostics only.
        original=adapters.AutoModelForImageTextToText;loading={}
        class Checked:
            @staticmethod
            def from_pretrained(*args,**kwargs):
                model,info=original.from_pretrained(*args,**kwargs,output_loading_info=True)
                if any(info.values()):raise ValueError('Native base checkpoint loading differs: '+str(info))
                loading.update({k:sorted(v) if isinstance(v,set) else v for k,v in info.items()})
                return model
        adapters.AutoModelForImageTextToText=Checked
        try:self.model=from_pretrained(ROOT/'checkpoints/locus-2b',device=device,graphs=False)
        finally:adapters.AutoModelForImageTextToText=original
        self.model.eval().requires_grad_(False);self.core=self.model.base.model;self.lm=self.core.language_model
        if self.model.graph is not None or self.model.pgraph is not None or self.model.fast is not None:raise ValueError('Original graphs=False required')
        if self.model.base is not self.model.ad.model:raise ValueError('Unexpected native adapter/base topology')
        self.loading=dict(base_loading_info=loading,release=self.verify_release())
        self.capture=False;self.captured=None;self.last_fusion_audit={};self.lock=threading.Lock()
        self.processor=self.model.ad.processor
        self.deep_indexes=list(self.model.base.config.vision_config.deepstack_visual_indexes)
        if len(self.deep_indexes)!=3:raise ValueError('All three native DeepStack paths required')
        print('Native LOCUS base and every release tensor loaded exactly; all weights frozen',flush=True)

    def verify_release(self):
        m=self.model;named=dict(m.ad.model.named_parameters());seen=set();counts=dict(box_embed=0,decoder=0,backbone_override=0)
        with safe_open(str(ROOT/'checkpoints/locus-2b/model.safetensors'),framework='pt',device='cpu') as f:
            for key in f.keys():
                value=f.get_tensor(key)
                if key=='box_embed':actual=m.box_embed;kind='box_embed';value=value.reshape(actual.shape)
                elif key.startswith('decoder.'):actual=m.decoder.state_dict()[key[len('decoder.'):]];kind='decoder'
                elif key.startswith('weights.'):actual=named[key[len('weights.'):]];kind='backbone_override'
                else:raise ValueError('Unconsumed LOCUS release key: '+key)
                if list(value.shape)!=list(actual.shape) or not torch.equal(actual.detach().cpu(),value.to(actual.dtype)):raise ValueError('Release tensor copy differs: '+key)
                seen.add(key);counts[kind]+=1
        if counts['box_embed']!=1 or counts['decoder']!=len(m.decoder.state_dict()):raise ValueError('Incomplete native decoder/head release')
        if not counts['backbone_override']:raise ValueError('LOCUS release overrides missing')
        return dict(consumed_tensors=len(seen),counts=counts,all_release_values_equal=True)

    def prepare(self,image):
        self.model.ad.tok.padding_side='left'
        return self.processor(images=[image.convert('RGB')],text=[self.model.prefix],return_tensors='pt',**self.model.ad.proc_kwargs).to(self.device)

    @torch.inference_mode()
    def native(self,image,expression):
        return ground(self.model,image,[expression],accept=1.,verify=True,max_passes=8)[0]

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        if not self.lock.acquire(blocking=False):raise RuntimeError('Concurrent LOCUS runtime request forbidden')
        restores=[];handles=[]
        try:
            with Image.open(rgb_path) as source:image=source.convert('RGB')
            w,h=image.size
            if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3) or any(not np.array_equal(thermal[...,0],thermal[...,i]) for i in [1,2]):raise ValueError('Original paired geometry/repeated uint8 T required')
            a=self.prepare(image);b=self.prepare(Image.fromarray(thermal))
            if set(a)!=set(b):raise ValueError('Paired processor keys differ')
            for key in set(a)-{'pixel_values'}:
                if not torch.equal(a[key],b[key]):raise ValueError('Paired native text/grid fields differ: '+key)
            core=self.core;lm=self.lm;m=self.model;native_features=core.get_image_features;native_deep=lm._deepstack_process;native_prefill=m.prefill
            positions,_=core.get_rope_index(a['input_ids'],mm_token_type_ids=a['mm_token_type_ids'],image_grid_thw=a['image_grid_thw'],attention_mask=a['attention_mask'])
            state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,language_prefill_calls=0,deepstack_calls=0,head_calls=0,shared_prefill_calls=0)
            def features(pixel_values,image_grid_thw=None,**kwargs):
                if audit['rgb_encoder_calls'] or not torch.equal(pixel_values,a['pixel_values']) or not torch.equal(image_grid_thw,b['image_grid_thw']):raise ValueError('Unexpected native image prefill')
                af=native_features(pixel_values,image_grid_thw,**kwargs);bf=native_features(b['pixel_values'],b['image_grid_thw'],**kwargs)
                if len(af.pooler_output)!=1 or len(bf.pooler_output)!=1 or len(af.deepstack_features)!=3 or len(bf.deepstack_features)!=3:raise ValueError('One image plus all3DeepStack required')
                fused=raw_sum(af.pooler_output[0],bf.pooler_output[0]);deep=[]
                for x,y in zip(af.deepstack_features,bf.deepstack_features):
                    if len(x)!=1 or len(y)!=1:raise ValueError('Single-image split expected')
                    deep.append(raw_sum(x[0],y[0]))
                out=copy.copy(af);out.pooler_output=(fused,);out.deepstack_features=[(v,) for v in deep]
                out.last_hidden_state=raw_sum(af.last_hidden_state,bf.last_hidden_state)
                state.update(fused=fused,deep=deep)
                audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,raw_final_sum_exact=torch.equal(fused,af.pooler_output[0]+bf.pooler_output[0]),
                             raw_deepstack_sums_exact=all(torch.equal(v,x[0]+y[0]) for v,x,y in zip(deep,af.deepstack_features,bf.deepstack_features)),feature_shape=list(fused.shape),deepstack_shapes=[list(v.shape) for v in deep])
                if self.capture:state.update(rgb_output=af,thermal_output=bf,fused_output=out)
                return out
            def language(module,args,kwargs):
                mask=kwargs.get('visual_pos_masks')
                if mask is None:return
                hidden=kwargs['inputs_embeds'];expected=core.get_input_embeddings()(a['input_ids']).clone();expected[mask]=state['fused']
                actual_deep=kwargs.get('deepstack_visual_embeds')
                if not torch.equal(hidden,expected) or not torch.equal(mask,a['input_ids']==m.ad.image_token_id) or not torch.equal(kwargs['position_ids'],positions) or not torch.equal(kwargs['attention_mask'],a['attention_mask']):raise ValueError('Actual native language slots/geometry differ')
                if len(actual_deep)!=3 or any(not torch.equal(x,y) for x,y in zip(actual_deep,state['deep'])):raise ValueError('Actual language DeepStack bundle differs')
                audit['language_prefill_calls']+=1;audit['actual_language_inputs_exact']=True
                if self.capture:state.update(language_input=hidden.clone(),position_ids=kwargs['position_ids'].clone(),attention_mask=kwargs['attention_mask'].clone())
            def deepstack(hidden,visual_pos_masks,visual_embeds):
                i=audit['deepstack_calls']
                if i>=3 or not torch.equal(visual_embeds,state['deep'][i]):raise ValueError('Actual DeepStack feature differs')
                before=hidden.clone();out=native_deep(hidden,visual_pos_masks,visual_embeds)
                if not torch.equal(out[visual_pos_masks],before[visual_pos_masks]+state['deep'][i].to(before.dtype)) or not torch.equal(out[~visual_pos_masks],before[~visual_pos_masks]):raise ValueError('Native DeepStack actual update differs')
                audit['deepstack_calls']+=1;return out
            def prefill(inputs):
                out=native_prefill(inputs);state['prefix']=out;audit['shared_prefill_calls']+=1
                return out
            def head(module,args,kwargs):
                # The author forwards the fused prefix's JOINTLY UPDATED visual states to its head.
                if 'prefix' not in state:raise ValueError('Missing shared fused prefix')
                prefix=state['prefix'];vis=args[1]
                if len(vis)!=len(prefix['vis']) or any(not torch.equal(x,y) for x,y in zip(vis,prefix['vis'])):raise ValueError('Head does not consume fused-prefix joint visual states')
                if not torch.equal(args[2],prefix['xy']) or not torch.equal(args[3],prefix['vmask']):raise ValueError('Head geometry differs')
                audit['head_calls']+=1;audit['head_uses_joint_fused_prefix']=True
            handles.append(lm.register_forward_pre_hook(language,with_kwargs=True));handles.append(m.decoder.register_forward_pre_hook(head,with_kwargs=True))
            install(core,'get_image_features',features,restores);install(lm,'_deepstack_process',deepstack,restores);install(m,'prefill',prefill,restores)
            response=self.native(image,expression)
            if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','language_prefill_calls','shared_prefill_calls','head_calls']) or audit['deepstack_calls']!=3:raise ValueError('Native fusion/prefix call counts differ: '+str(audit))
            pred,error=parse_result(response,w,h);self.last_fusion_audit=audit
            if self.capture:state.update(inputs=a,thermal_inputs=b);self.captured=state
            return dict(response=response,pred_xyxy=pred,parse_error=error,width=w,height=h,input_phrase=expression,
                        prefix=m.prefix,head_prompt=m.prompt(expression),image_grid_thw=a['image_grid_thw'].tolist(),fusion_audit=audit)
        finally:
            for handle in handles:handle.remove()
            for obj,name,present,value in reversed(restores):
                if present:setattr(obj,name,value)
                else:delattr(obj,name)
            self.lock.release()
