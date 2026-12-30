"""GroundingGPT single-image model and coordinate decoding."""
import sys
from pathlib import Path
from rec_prompts_and_boxes import SPECS, groundinggpt_boxes, task_prompt

ROOT = Path(__file__).resolve().parents[1]


class GroundingGPTRuntime:
    def __init__(self,checkpoint,device):
        import os,torch
        import torchvision.transforms._functional_tensor as functional_tensor
        sys.modules.setdefault('torchvision.transforms.functional_tensor',functional_tensor)
        self.torch=torch;self.device=torch.device(device);torch.cuda.set_device(self.device)
        sys.path.insert(0,str(ROOT/'vendor/GroundingGPT'))
        os.environ.setdefault('GROUNDINGGPT_IMAGEBIND_CHECKPOINT',str(ROOT/'checkpoints/groundinggpt-aux/imagebind_huge.pth'))
        from lego.model.builder import CONFIG,load_pretrained_model
        CONFIG.device=str(self.device)
        self.model,self.tokenizer,self.processor,_,_=load_pretrained_model(str(checkpoint))
        self.model.eval().requires_grad_(False);self.model.get_model().vision_tower[0].eval().requires_grad_(False)
        if int(self.processor.crop_size['height'])!=336:raise ValueError('Expected native CLIP336')
        self.loading=dict(loader='Exact author load_pretrained_model; does not expose loading_info',image_processor=self.processor.to_dict(),model_dtype=str(self.model.dtype))
    def __call__(self,path,expression,seed):
        from PIL import Image
        from lego import conversation as conversation_lib
        from lego.conversation import SeparatorStyle
        from lego.constants import DEFAULT_IMAGE_START_TOKEN,DEFAULT_IMAGE_END_TOKEN,DEFAULT_IMAGE_PATCH_TOKEN,IMAGE_TOKEN_INDEX
        from lego.mm_utils import load_image_square,tokenizer_image_token,KeywordsStoppingCriteria,postprocess_output
        torch=self.torch;torch.manual_seed(seed);torch.cuda.manual_seed(seed)
        with Image.open(path) as im:w,h=im.size
        image=load_image_square(str(path),self.processor)
        # Author CLI uses half input; model builder retains its author BF16 model.
        pixels=self.processor.preprocess(image,return_tensors='pt')['pixel_values'].half().to(self.device)
        query=task_prompt(expression,'groundinggpt');conv=conversation_lib.default_conversation.copy()
        tokens=DEFAULT_IMAGE_START_TOKEN+DEFAULT_IMAGE_PATCH_TOKEN*576+DEFAULT_IMAGE_END_TOKEN
        conv.append_message(conv.roles[0],tokens+'\n'+query);conv.append_message(conv.roles[1],None)
        prompt=conv.get_prompt();ids=tokenizer_image_token(prompt,self.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(self.device)
        stop=conv.sep if conv.sep_style!=SeparatorStyle.TWO else conv.sep2
        criteria=KeywordsStoppingCriteria([stop],self.tokenizer,ids)
        with torch.inference_mode():generated=self.model.generate(ids,images=pixels,videos=None,sounds=None,stopping_criteria=[criteria],**SPECS['groundinggpt']['generation'])
        raw=self.tokenizer.decode(generated[0,ids.shape[1]:]).strip()
        native=postprocess_output(raw,str(path))
        if native.endswith(stop):native=native[:-len(stop)]
        return dict(**groundinggpt_boxes(native,w,h),query=query,rendered_chat_prompt=prompt,response=raw,author_postprocessed_response=native,original_size=[w,h],processor_tensor_shapes={'pixel_values':list(pixels.shape)},output_tokens=int(generated.shape[1]-ids.shape[1]))
