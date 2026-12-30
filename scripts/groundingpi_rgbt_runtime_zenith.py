"""GroundingPI frozen RGB+T: exact native Engine, raw image features before text."""
import base64,contextlib,io,mimetypes,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
PI=ROOT/'vendor/GroundingPI'
sys.path[:0]=[str(PI),str(ROOT/'scripts'),str(ROOT)]
from groundingpi_protocol import prepare_phrase,build_refer_bbox_prompt,pixel_box
from grounding_pi.client import parse_response


def raw_sum(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
        raise ValueError('Paired projected features differ in shape/dtype/device')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Nonfinite native image features')
    result=a+b
    if not torch.isfinite(result).all():raise ValueError('Nonfinite raw RGB+T sum')
    return result


def validate_pair(rgb_path,thermal):
    with Image.open(rgb_path) as im:w,h=im.size
    if thermal.dtype!=np.uint8 or thermal.shape!=(h,w,3):
        raise ValueError('Original paired geometry/uint8 first-channel contract differs')
    if not(np.array_equal(thermal[:,:,0],thermal[:,:,1]) and np.array_equal(thermal[:,:,0],thermal[:,:,2])):
        raise ValueError('Thermal channels must repeat stored first channel')


def request_body(path,phrase,max_tokens=4096):
    mime=mimetypes.guess_type(str(path))[0]
    if mime not in {'image/jpeg','image/png','image/webp'}:raise ValueError('Unsupported native image type')
    return dict(model='groundingpi',temperature=0,max_tokens=max_tokens,
        skip_special_tokens=False,spaces_between_special_tokens=False,
        messages=[dict(role='user',content=[
            dict(type='image_url',image_url=dict(url=f'data:{mime};base64,'+base64.b64encode(Path(path).read_bytes()).decode('ascii'))),
            dict(type='text',text=build_refer_bbox_prompt(phrase))])])


def decode_response(response,w,h):
    native=parse_response(response,task='bbox')
    boxes=[list(box) for pred in native.predictions for box in (pred.coordinates or ())] if native.valid else []
    chosen=boxes[0] if boxes else None
    return dict(raw_answer=native.raw_output,finish_reason=native.finish_reason,
        parse_error=native.parse_error,usage=native.usage,all_normalized_boxes=boxes,
        normalized_box=chosen,pred_xyxy=pixel_box(chosen,w,h))


def loading_json(value):
    # The native Transformers 5.7 fork returns key diagnostics as sets.
    # Preserve every diagnostic while making the audit JSON serializable.
    if isinstance(value,set):return sorted(loading_json(v) for v in value)
    if isinstance(value,dict):return {k:loading_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [loading_json(v) for v in value]
    return value


@contextlib.contextmanager
def capture_loading(records):
    from transformers import PreTrainedModel
    original=PreTrainedModel.__dict__['from_pretrained'];function=original.__func__
    def wrapped(cls,*a,**kw):
        wanted=kw.get('output_loading_info',False);kw['output_loading_info']=True
        model,info=function(cls,*a,**kw)
        records.append(loading_json(dict(model_class=cls.__name__,**info)))
        return (model,info) if wanted else model
    PreTrainedModel.from_pretrained=classmethod(wrapped)
    try:yield
    finally:PreTrainedModel.from_pretrained=original


class Runtime:
    def __init__(self,device='cuda:0'):
        if os.environ.get('IMAGE_MAX_TOKEN_NUM')!='512':raise ValueError('Native IMAGE_MAX_TOKEN_NUM=512 required')
        from infer.serve_vlm import Engine
        args=SimpleNamespace(model='weights/vlm',served_model_name='groundingpi',device=device,
            dtype='bfloat16',attn_implementation='sdpa',non_thinking=True,max_images=1,
            max_new_tokens=8192,temperature=0.,top_p=1.,top_k=0,repetition_penalty=1.,stop=[],max_model_len=16384)
        self.device=torch.device(device);torch.cuda.set_device(self.device)
        records=[]
        with capture_loading(records):self.engine=Engine(args)
        self.model=self.engine.model.eval().requires_grad_(False)
        self.processor=self.engine.processor
        if len(records)!=1 or records[0]['model_class']!='GroundingPIForConditionalGeneration':
            raise ValueError('Native GroundingPI loading diagnostics missing')
        bad={k:records[0].get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs'] if records[0].get(k)}
        if bad:raise ValueError('Official GroundingPI weight mismatch: '+str(bad))
        self.loading=records;self.capture=False;self.captured=None;self.last_fusion_audit={}

    def native(self,path,expression):
        phrase=prepare_phrase(expression)
        with Image.open(path) as im:w,h=im.size
        body=request_body(path,phrase)
        return dict(**decode_response(self.engine.complete(body),w,h),input_phrase=phrase,query=build_refer_bbox_prompt(phrase))

    @torch.inference_mode()
    def __call__(self,rgb_path,thermal,expression):
        validate_pair(rgb_path,thermal)
        if not self.engine.lock.acquire(blocking=False):raise RuntimeError('Concurrent requests unsupported')
        # Release immediately: Engine.complete owns the original request lock.
        self.engine.lock.release()
        core=self.model.model
        native_features=core.get_image_features
        t_inputs=self.processor.image_processor(images=[Image.fromarray(thermal)],return_tensors='pt')
        t_inputs={k:v.to(self.device) if hasattr(v,'to') else v for k,v in t_inputs.items()}
        if 'pixel_values' not in t_inputs or 'image_grid_thw' not in t_inputs:raise ValueError('Native processor fields absent')
        state={};audit=dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0)
        handles=[]

        def paired_features(pixel_values,image_grid_thw=None,patch_positions=None):
            if audit['fusion_calls']:raise ValueError('Unexpected repeated native visual prefill')
            if not torch.equal(image_grid_thw,t_inputs['image_grid_thw']):raise ValueError('Native paired image grids differ')
            if pixel_values.shape!=t_inputs['pixel_values'].shape:raise ValueError('Native paired pixel patch shapes differ')
            t_positions=t_inputs.get('patch_positions')
            if (patch_positions is None)!=(t_positions is None) or (patch_positions is not None and not torch.equal(patch_positions,t_positions)):
                raise ValueError('Native paired patch positions differ')
            a=native_features(pixel_values,image_grid_thw,patch_positions=patch_positions)
            b=native_features(t_inputs['pixel_values'],t_inputs['image_grid_thw'],patch_positions=t_positions)
            if len(a)!=1 or len(b)!=1:raise ValueError('One native image feature group required')
            fused=raw_sum(a[0],b[0]);state['fused']=fused
            audit.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,raw_sum_exact=torch.equal(fused,a[0]+b[0]),
                feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),pixel_shape=list(pixel_values.shape),
                pixel_dtype=str(pixel_values.dtype),grid=image_grid_thw.tolist(),native_positions_equal=True)
            if self.capture:
                state.update(rgb_pixels=pixel_values.detach().clone(),thermal_pixels=t_inputs['pixel_values'].detach().clone(),
                    grid=image_grid_thw.detach().clone(),rgb_features=a[0].detach().clone(),thermal_features=b[0].detach().clone())
                if patch_positions is not None:state['positions']=patch_positions.detach().clone()
            return [fused]

        def core_input(module,args,kwargs):
            ids=kwargs.get('input_ids',args[0] if args else None)
            if ids is not None and ids.shape[1]>1:
                if 'ids' in state:raise ValueError('Repeated native language prefill')
                state['ids']=ids.detach().clone()

        def language_input(module,args,kwargs):
            hidden=kwargs.get('inputs_embeds')
            if hidden is None or hidden.shape[1]==1:return
            ids=state['ids'];mask=ids==self.model.config.image_token_id
            if int(mask.sum())!=state['fused'].shape[0]:raise ValueError('Actual image slot count mismatch')
            image_exact=torch.equal(hidden[mask],state['fused'])
            base=self.model.get_input_embeddings()(ids)
            text_exact=torch.equal(hidden[~mask],base[~mask])
            if not image_exact or not text_exact:raise ValueError('Actual language slots do not equal raw sum/native text')
            audit.update(language_prefill_calls=audit['language_prefill_calls']+1,language_image_slots_exact=image_exact,nonimage_slots_native=text_exact)
            if self.capture:state.update(language_input=hidden.detach().clone(),native_embeddings=base.detach().clone())

        handles.append(core.register_forward_pre_hook(core_input,with_kwargs=True))
        handles.append(core.language_model.register_forward_pre_hook(language_input,with_kwargs=True))
        core.get_image_features=paired_features
        try:result=self.native(rgb_path,expression)
        finally:
            core.get_image_features=native_features
            for handle in handles:handle.remove()
        if any(audit[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls']):
            raise ValueError('Native RGB-T encoding/consumer call count differs: '+str(audit))
        self.last_fusion_audit=audit;self.captured=state if self.capture else None
        result.update(fusion_audit=audit,rendered_chat_prompt=self.processor.tokenizer.decode(state['ids'][0],skip_special_tokens=False))
        return result
