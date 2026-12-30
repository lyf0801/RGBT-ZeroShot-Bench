"""Official ASMv2 REC inference and square-pad box inversion."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'vendor/AllSeeing/all-seeing-v2'
COMMIT = '5cb8cea069286efb0bfba9e4926ad77f353c9214'
REVISION = 'dc06175574bb8a3bc33f2441e760437f88be1113'
PROMPT = 'Please provide the bounding box coordinate of the region this sentence describes: '

def parse_box(answer, width, height):
    import torch
    # Official evaluator uses the first double-bracket list and its first box.
    matches = re.findall(r'\[\[.*?\]\]', answer)
    if not matches:
        return None
    try:
        values = json.loads(matches[0])[0]
        if len(values) != 4 or not all(type(v) in (int,float) for v in values):
            return None
        box = torch.tensor(values, dtype=torch.float32).view(1,4)
        if not torch.isfinite(box).all():
            return None
        # Exact official float32 division, scaling, then integer pad offset.
        box = box / 999
        box *= max(width,height)
        if height < width:
            box[:,1::2] -= (width-height)//2
        elif width < height:
            box[:,0::2] -= (height-width)//2
        pred = box[0].tolist()
        return pred if pred[2] > pred[0] and pred[3] > pred[1] else None
    except (ValueError,TypeError,IndexError,RuntimeError):
        return None

class ASMv2Runtime:
    def __init__(self, model_path, device):
        import torch
        sys.path.insert(0,str(SOURCE))
        from llava.model.builder import load_pretrained_model
        from llava.utils import disable_torch_init
        from transformers import AutoConfig
        torch.cuda.set_device(torch.device(device))
        disable_torch_init()
        config = AutoConfig.from_pretrained(str(model_path))
        if config.mm_vision_tower != 'openai/clip-vit-large-patch14-336':
            raise ValueError('Unexpected official vision tower')
        # Only relocate an identical official CLIP; checkpoint config stays intact.
        config.mm_vision_tower = str(ROOT/'checkpoints/clip-vit-large-patch14-336')
        self.tokenizer,self.model,self.processor,_ = load_pretrained_model(
            str(model_path),None,'asmv2-13b',device=device,config=config)
        self.model.eval()
        self.device = device

    def __call__(self,image,phrase,index):
        import torch
        from llava.constants import IMAGE_TOKEN_INDEX,DEFAULT_IMAGE_TOKEN
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images,tokenizer_image_token
        conv = conv_templates['vicuna_v1'].copy()
        conv.append_message(conv.roles[0],DEFAULT_IMAGE_TOKEN+'\n'+PROMPT+phrase)
        conv.append_message(conv.roles[1],None)
        prompt = conv.get_prompt()
        ids = tokenizer_image_token(prompt,self.tokenizer,IMAGE_TOKEN_INDEX,return_tensors='pt').unsqueeze(0).to(self.device)
        pixels = process_images([image],self.processor,self.model.config).to(device=self.device,dtype=torch.float16)
        with torch.inference_mode():
            output = self.model.generate(ids,images=pixels,do_sample=False,temperature=0,
                top_p=None,num_beams=1,max_new_tokens=128,use_cache=True)
        answer = self.tokenizer.batch_decode(output[:,ids.shape[1]:],skip_special_tokens=True)[0].strip()
        return answer,prompt
