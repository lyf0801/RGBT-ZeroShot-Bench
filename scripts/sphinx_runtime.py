"""Official SPHINX REC route, retaining official square-canvas geometry."""
import math
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = '3777c43940ddfb45d3bc1046b118ca4401747ee2'
PROMPT = 'Please provide the bounding box coordinate of the region this sentence describes: {}.'


def parse_box(response, width, height):
    match = re.search(r'\[(.*?)\]', response)
    raw = match.group(1) if match else response.split(']')[0]
    try:
        values = [float(v.strip()) for v in raw.split(',')]
    except ValueError:
        return None
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return None
    side = max(width, height)
    pad_x, pad_y = (side - width) // 2, (side - height) // 2
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return None
    # Same IoU as official evaluation in the padded canvas; do not clip.
    return [x1*side-pad_x, y1*side-pad_y, x2*side-pad_x, y2*side-pad_y]


class SphinxRuntime:
    def __init__(self, checkpoint, device='cuda:0'):
        import torch
        sys.path.insert(0, str(ROOT / 'vendor/LLaMA2-Accessory'))
        from SPHINX import SPHINXModel
        torch.cuda.set_device(torch.device(device))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.model = SPHINXModel.from_pretrained(
                pretrained_path=str(checkpoint), with_visual=True,
                dtype=torch.bfloat16, device=torch.device(device).type).eval()
        for warning in caught:
            if 'checkpoint and model mismatch' in str(warning.message):
                raise ValueError(str(warning.message))
            warnings.warn(warning.message, warning.category)
        self.model.requires_grad_(False)

    def __call__(self, image_path, phrase):
        import torch
        from PIL import Image
        with Image.open(image_path) as source:
            image = source.convert('RGB')
        with torch.inference_mode():
            answer = self.model.generate_response(
                [[PROMPT.format(phrase), None]], image,
                max_gen_len=30, temperature=0.1, top_p=0.75, seed=1)
        return dict(response=answer, pred_xyxy=parse_box(answer, image.width, image.height),
                    width=image.width, height=image.height)
