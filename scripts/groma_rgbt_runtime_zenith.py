"""Frozen Groma RGB-T: sum all DINO outputs before global/DDETR/ROI fan-out."""
import copy
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT)]
from cogvlm_groma_runtime import Groma as NativeGroma, groma_instructions

REVISION = '6614b2f0fd0fe509121b3420040d119a5d67e556'

def raw_sum(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError('Paired native DINO features must have equal shape/dtype/device')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Nonfinite native DINO features')
    result = a + b
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite raw DINO feature sum')
    return result

def validate_pair(image, thermal):
    if thermal.dtype != np.uint8 or thermal.ndim != 3 or thermal.shape[2] != 3:
        raise ValueError('Thermal must be stored uint8 first channel repeated3')
    if image.size != (thermal.shape[1], thermal.shape[0]):
        raise ValueError('Original paired dimensions differ')
    if not (np.array_equal(thermal[...,0],thermal[...,1]) and np.array_equal(thermal[...,0],thermal[...,2])):
        raise ValueError('Thermal channels differ')

class Runtime(NativeGroma):
    def __init__(self, device='cuda:0'):
        super().__init__(device)
        self.capture = False
        self.captured = None
        self.last_fusion_audit = {}

    def prepare_pixels(self, image):
        # Reuse exactly the current native MMDetection transform objects.
        bgr = np.asarray(image)[:,:,::-1].copy()
        data = dict(img=bgr,img_fields=['img'],bbox_fields=[],mask_fields=[],seg_fields=[],
                    img_shape=bgr.shape,ori_shape=bgr.shape)
        for transform in self.transforms:
            data = transform(data)
        pixels = torch.from_numpy(np.ascontiguousarray(data['img'].transpose(2,0,1))).unsqueeze(0).to(self.device)
        if list(pixels.shape) != [1,3,448,448] or pixels.dtype != torch.float32:
            raise ValueError('Native Groma 448/FP32 image contract changed')
        return pixels

    def native(self, image, expression, template_index):
        return super().__call__(image,expression,template_index)

    @torch.inference_mode()
    def __call__(self, image, thermal, expression, template_index):
        validate_pair(image,thermal)
        rgb_pixels = self.prepare_pixels(image)
        t_pixels = self.prepare_pixels(Image.fromarray(thermal))
        model = self.model
        encoder = model.perceiver.vis_encoder
        original_forward = encoder.forward
        original_embeddings = model.get_input_embeddings
        audit = dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,
                     global_bridge_calls=0,ddetr_input_calls=0,ddetr_calls=0,roi_calls=0,
                     language_prefill_calls=0,all_hidden_states_raw_sum_exact=False,
                     global_input_fused=False,ddetr_input_fused=False,roi_inputs_fused=False,
                     language_visual_slots_exact=False,nonimage_slots_native=False,
                     refer_boxes_supplied=False,ground_boxes_supplied=False)
        state = {}
        def fused_forward(pixels,*args,**kwargs):
            if audit['fusion_calls'] or not torch.equal(pixels,rgb_pixels):
                raise ValueError('Unexpected/repeated native DINO image call')
            a = original_forward(pixels,*args,**kwargs);audit['rgb_encoder_calls']+=1
            b = original_forward(t_pixels,*args,**kwargs);audit['thermal_encoder_calls']+=1
            if a.hidden_states is None or len(a.hidden_states)!=len(b.hidden_states):
                raise ValueError('Native DINO hidden-state outputs differ')
            if a.attentions is not None or b.attentions is not None:
                raise ValueError('Attention-output fusion is not part of this REC contract')
            result = copy.copy(a)
            result.hidden_states = tuple(raw_sum(x,y) for x,y in zip(a.hidden_states,b.hidden_states))
            result.last_hidden_state = raw_sum(a.last_hidden_state,b.last_hidden_state)
            if a.pooler_output is not None:
                result.pooler_output = raw_sum(a.pooler_output,b.pooler_output)
            audit.update(fusion_calls=1,all_hidden_states_raw_sum_exact=True,
                         hidden_state_count=len(result.hidden_states),
                         hidden_state_shape=list(result.hidden_states[-1].shape),
                         feature_dtype=str(result.hidden_states[-1].dtype))
            state['hidden_states'] = result.hidden_states
            if self.capture:
                self.captured = dict(rgb_hidden_states=[x.cpu() for x in a.hidden_states],
                                     thermal_hidden_states=[x.cpu() for x in b.hidden_states],
                                     fused_hidden_states=[x.cpu() for x in result.hidden_states],
                                     rgb_pixels=rgb_pixels.cpu(),thermal_pixels=t_pixels.cpu())
            return result
        def root_pre(module,args,kwargs):
            if kwargs.get('refer_boxes') is not None or kwargs.get('ground_boxes') is not None:
                raise ValueError('No external or GT region prompts permitted')
        def global_pre(module,args):
            h=state['hidden_states'][model.perceiver.config.vis_output_layer][:,1:]
            bs,n,c=h.shape;side=int(n**.5);h=h.reshape(bs,side,side,c)
            expected=torch.cat((h[:,0::2,0::2],h[:,1::2,0::2],h[:,0::2,1::2],h[:,1::2,1::2]),dim=-1).reshape(bs,n//4,c*4)
            if not torch.equal(args[0],expected):raise ValueError('Global bridge did not consume fused DINO features')
            audit.update(global_bridge_calls=audit['global_bridge_calls']+1,global_input_fused=True)
        def global_out(module,args,out):state['image_features']=out
        def projection_pre(module,args):
            h=torch.stack(state['hidden_states'][-4:]).mean(dim=0)[:,1:]
            bs,n,c=h.shape;side=int(n**.5);expected=h.reshape(bs,side,side,c).permute(0,3,1,2).contiguous()
            if not torch.equal(args[0],expected):raise ValueError('DDETR projector did not consume fused last4 DINO states')
            audit.update(ddetr_input_calls=audit['ddetr_input_calls']+1,ddetr_input_fused=True)
        def ddetr_out(module,args,out):
            audit['ddetr_calls']+=1
        def roi_pre(module,args):
            expected=[x[:,1:] for x in state['hidden_states'][-3:]]
            if len(args[0])!=3 or not all(torch.equal(x,y) for x,y in zip(args[0],expected)):
                raise ValueError('ROI encoder did not consume fused last3 DINO states')
            state['selected_boxes']=[x.clone() for x in args[1]]
            audit.update(roi_calls=audit['roi_calls']+1,roi_inputs_fused=True,
                         selected_regions=sum(len(x) for x in args[1]))
        def roi_out(module,args,out):state['region_features']=torch.cat(out)
        def embeddings(ids):
            out=original_embeddings(ids)
            if ids.ndim==2 and ids.shape[1]>1:
                state['expanded_ids']=ids.clone();state['text_embeddings']=out.clone()
            return out
        def language_pre(module,args,kwargs):
            if kwargs.get('past_key_values') is not None:return
            embeds=kwargs['inputs_embeds'];ids=state['expanded_ids'];expected=state['text_embeddings'].clone()
            expected.masked_scatter_((ids==model.img_token_id)[:,:,None],state['image_features'].to(expected.dtype))
            expected.masked_scatter_((ids==model.reg_token_id)[:,:,None],state['region_features'].to(expected.dtype))
            if (ids==model.refer_feat_token_id).any():raise ValueError('Unexpected referring region feature prompt')
            if not torch.equal(embeds,expected):raise ValueError('Actual Llama inputs differ from fused global/ROI plus original text')
            audit.update(language_prefill_calls=audit['language_prefill_calls']+1,
                         language_visual_slots_exact=True,nonimage_slots_native=True,
                         global_token_count=int((ids==model.img_token_id).sum()),
                         language_sequence_length=ids.shape[1])
            if self.capture:
                self.captured.update(selected_boxes=[x.cpu() for x in state['selected_boxes']],
                    image_features=state['image_features'].cpu(),region_features=state['region_features'].cpu(),
                    expanded_ids=ids.cpu(),text_embeddings=state['text_embeddings'].cpu(),language_inputs_embeds=embeds.cpu())
        handles=[model.register_forward_pre_hook(root_pre,with_kwargs=True),
                 model.img_txt_bridge.register_forward_pre_hook(global_pre),
                 model.img_txt_bridge.register_forward_hook(global_out),
                 model.perceiver.ddetr_transformer.register_forward_hook(ddetr_out),
                 model.region_encoder.register_forward_pre_hook(roi_pre),
                 model.region_encoder.register_forward_hook(roi_out),
                 model.llm.model.register_forward_pre_hook(language_pre,with_kwargs=True)]
        handles.extend(p.register_forward_pre_hook(projection_pre) for p in model.perceiver.input_proj)
        encoder.forward=fused_forward;model.get_input_embeddings=embeddings
        try:
            result=super().__call__(image,expression,template_index)
        finally:
            encoder.forward=original_forward;model.get_input_embeddings=original_embeddings
            for handle in handles:handle.remove()
        if not all(audit[k]==1 for k in ['fusion_calls','global_bridge_calls','ddetr_calls','roi_calls','language_prefill_calls']):
            raise ValueError(f'Unexpected fusion consumer call counts: {audit}')
        if audit['ddetr_input_calls']!=len(model.perceiver.input_proj):raise ValueError('Missing DDETR projected scale')
        self.last_fusion_audit=audit
        return dict(result,fusion_audit=audit)
