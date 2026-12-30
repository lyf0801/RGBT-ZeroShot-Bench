"""Author-released IoU-PD student, original RGB, native grounding instruction."""
import math
import hashlib
import numpy as np
import re
import time
from pathlib import Path

import torch
from PIL import Image

PROMPT = 'Please provide the bounding box coordinate of the region this sentence describes: {expression}.'
NUMBER = r'(?:[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf(?:inity)?))'
QUAD = re.compile(r'[\[(]\s*(' + NUMBER + r')\s*,\s*(' + NUMBER +
                  r')\s*,\s*(' + NUMBER + r')\s*,\s*(' + NUMBER + r')\s*[\])]', re.IGNORECASE)


def parse_boxes(text, width, height):
    """First explicit coordinate tuple; canonicalize and clip per paper App. B.2.

    The publisher specifies 1000-scale xyxy, canonicalization and clipping, but
    does not release the full fallback parser. The explicit four-field grammar
    and first-box selection here are recorded benchmark interface decisions.
    Never infer a different scale from GT or select a later valid candidate.
    """
    fields = [[float(v) for v in match.groups()] for match in QUAD.finditer(text)]
    boxes = []
    for values in fields:
        if not all(math.isfinite(v) for v in values):
            boxes.append(None)
            continue
        x1, x2 = sorted((min(1000., max(0., values[0])), min(1000., max(0., values[2]))))
        y1, y2 = sorted((min(1000., max(0., values[1])), min(1000., max(0., values[3]))))
        boxes.append([x1 * width / 1000, y1 * height / 1000,
                      x2 * width / 1000, y2 * height / 1000] if x1 < x2 and y1 < y2 else None)
    first = boxes[0] if boxes else None
    return dict(pred_xyxy=first, candidate_boxes=boxes, raw_coordinate_fields=fields,
                parse_error=None if first else ('invalid_first_box' if fields else 'no_explicit_coordinate_quad'))


class Runtime:
    def __init__(self, checkpoint, device, root=None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        print('Loading verified official IoU-PD student (dtype=auto, no offload)', flush=True)
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        model, info = Qwen3VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype='auto', device_map={'': str(self.device)},
            local_files_only=True, output_loading_info=True)
        bad = {k: info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if bad:
            raise RuntimeError(f'IoU-PD checkpoint failed strict loading: {bad}')
        self.model = model.eval().requires_grad_(False)
        self.loading = dict(loading_info=info, model_class=type(model).__name__,
                            parameter_count=sum(p.numel() for p in model.parameters()),
                            dtype=str(model.dtype), attention=model.config._attn_implementation,
                            quantization=False, cpu_offload=False,
                            image_processor=self.processor.image_processor.to_dict())

    def __call__(self, path, expression):
        with Image.open(path) as source:array=np.asarray(source)
        if array.ndim==3:array=array[...,0]
        if array.ndim!=2 or array.dtype!=np.uint8:raise ValueError('Expected uint8 thermal channel')
        array=np.ascontiguousarray(np.repeat(array[...,None],3,axis=2))
        image=Image.fromarray(array)
        pixel_sha=hashlib.sha256(array.tobytes()).hexdigest()
        width, height = image.size
        query = PROMPT.format(expression=expression)
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': query}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], padding=True, return_tensors='pt').to(self.device)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=128, do_sample=False, use_cache=True)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        answer_ids = generated[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(answer_ids, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
        return dict(modality='T',thermal_pixels_sha256=pixel_sha,**parse_boxes(response, width, height), response=response, query=query,
                    original_size=[width, height], image_grid_thw=inputs['image_grid_thw'].tolist(),
                    processor_tensor_shapes={k: list(v.shape) for k, v in inputs.items() if torch.is_tensor(v)},
                    input_tokens=int(inputs.input_ids.shape[1]), output_tokens=int(answer_ids.shape[1]),
                    generation_seconds=elapsed,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
