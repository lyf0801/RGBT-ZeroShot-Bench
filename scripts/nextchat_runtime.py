"""Official NExT-Chat REC inference wrapper (RGB only)."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO_COMMIT='1e6c20f7e88feea44985e6dacbddc3c4d5701e3e'
WEIGHT_REVISION='847d40d31871c36a846df45d3d7ddb69ea99d559'
CLIP_REVISION='ce19dc912ca5cd21c8a653c79e251e808ccabcd1'

def build_runtime(model_path, clip_path, sam_path):
    import torch
    import types
    # The upstream mllm.utils package imports Gradio at module import, although REC
    # inference never uses UI symbols. Keep the inference env minimal with an empty UI stub.
    try:
        import gradio  # noqa: F401
    except ModuleNotFoundError:
        sys.modules['gradio']=types.ModuleType('gradio')
    from mmengine import Config
    sys.path.insert(0,str(ROOT/'vendor/NextChat'))
    from mllm.models.builder.build_nextchat import load_pretrained_nextchat
    from mllm.dataset.builder import prepare_interactive
    from mllm.dataset.process_function import PlainBoxFormatter
    model_args=Config(dict(
        type='nextchat',version='v1',cache_dir=None,model_name_or_path=str(model_path),
        vision_tower=str(clip_path),pretrain_mm_mlp_adapter=None,pretrained_mm_projector=None,
        sam_path=str(sam_path),mm_vision_select_layer=-2,model_max_length=2048,
        freeze_backbone=False,tune_mm_mlp_adapter=False,freeze_mm_mlp_adapter=False,
        is_multimodal=True,sep_image_conv_front=False,image_token_len=576,mm_use_im_start_end=True,
        mm_projector_depth=2,
        target_processor=dict(boxes=dict(type='PlainBoxFormatter')),
        process_func_args=dict(conv=dict(type='ChatConvProcess'),target=dict(type='BoxFormatProcess'),
          text=dict(type='ChatTextProcess'),image=dict(type='ChatImageProcessor')),
        conv_args=dict(conv_template='vicuna_v1.1',transforms=dict(type='Expand2square'),
          tokenize_kwargs=dict(truncation_size=2048)),
        gen_kwargs_set_pad_token_id=True,gen_kwargs_set_bos_token_id=True,gen_kwargs_set_eos_token_id=True))
    training_args=Config(dict(bf16=True,fp16=False,device='cuda',fsdp=None))
    model,preprocessor=load_pretrained_nextchat(model_args,training_args)
    model.to(dtype=torch.bfloat16,device='cuda').eval()
    # The official web demo registers the formatter after loading the model.
    # prepare_interactive's REC/box process requires this target entry.
    preprocessor['target']={'boxes':PlainBoxFormatter()}
    # The official inference dataset/dialogue processor. Its to_model_input sends tensors to CUDA 0,
    # which is the selected physical device under CUDA_VISIBLE_DEVICES.
    print('NExT-Chat official checkpoint and 336px CLIP loaded; inference uses REC coordinate head.',flush=True)
    return model,preprocessor,model_args,prepare_interactive

class NextChatRuntime:
    def __init__(self,model_path,clip_path,sam_path):
        self.model,self.preprocessor,self.model_args,self.prepare_interactive=build_runtime(model_path,clip_path,sam_path)
    def __call__(self,image_path,phrase):
        import torch
        from PIL import Image
        image=Image.open(image_path).convert('RGB'); w,h=image.size
        # SingleImageInteractive stores image/dialogue state and asserts that no
        # image is already set, so create a fresh official wrapper for each sample.
        conv=self.prepare_interactive(self.model_args,self.preprocessor)
        conv.set_image(image)
        conv.append_message('human',f'Where is {phrase} in the image?')
        inputs=conv.to_model_input()
        # The official finetune/evaluation pipeline sets gen_kwargs.use_cache=True;
        # generate_rec reads this key explicitly instead of applying a default.
        inputs['use_cache']=True
        # Interactive helper leaves attention_mask=None; the Trainer collator
        # supplies the equivalent all-ones mask for an unpadded single prompt.
        if inputs.get('attention_mask') is None:
            inputs['attention_mask']=torch.ones_like(inputs['input_ids'])
        with torch.inference_mode():
            raw=self.model.generate_rec(**inputs)
        if raw.ndim==1: raw=raw[None,:]
        # Official demo de_transform_box: undo Expand2square padding in normalized xyxy.
        square=raw.float().clone()*max(w,h)
        pad=(max(w,h)-min(w,h))//2
        if w<h: square[:,0]-=pad; square[:,2]-=pad
        elif w>h: square[:,1]-=pad; square[:,3]-=pad
        box=square.detach().cpu()[0].tolist()
        if not all(__import__('math').isfinite(x) for x in box) or box[2]<=box[0] or box[3]<=box[1]:
            box=None
        return {'pred_xyxy':box,'raw_normalized_xyxy':raw.float().detach().cpu()[0].tolist(),'width':w,'height':h}
