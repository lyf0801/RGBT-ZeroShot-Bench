"""Official Youtu-VL demo inference, direct native box output only."""
import math
import re
import time

import torch
from PIL import Image

PROMPT = 'Please provide the bounding box coordinate of the region this sentence describes: {expression}'
BOX = re.compile(r'<box>\s*<x_([\d\.]+)>\s*<y_([\d\.]+)>\s*<x_([\d\.]+)>\s*<y_([\d\.]+)>\s*</box>')


def parse_boxes(text):
    # Official generate(img_input=...) has ALREADY converted coordinate token IDs
    # back to original pixels. A second rescale here would be an evaluation bug.
    fields = [[float(v) for v in match.groups()] for match in BOX.finditer(text)]
    boxes = []
    for values in fields:
        if all(math.isfinite(v) for v in values) and values[0] < values[2] and values[1] < values[3]:
            boxes.append(values)
        else:
            boxes.append(None)
    first = boxes[0] if boxes else None
    return dict(pred_xyxy=first, candidate_boxes=boxes, raw_coordinate_fields=fields,
                parse_error=None if first is not None else 'missing_or_invalid_first_native_box')


class Runtime:
    def __init__(self, checkpoint, device, root=None):
        from transformers import AutoProcessor, AutoModelForCausalLM
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        model, info = AutoModelForCausalLM.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2',
            device_map={'': str(self.device)}, trust_remote_code=True, local_files_only=True,
            output_loading_info=True)
        bad = {k: info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if bad:
            raise RuntimeError(f'Youtu-VL checkpoint did not load strictly: {bad}')
        self.model = model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), use_fast=True,
                                                       trust_remote_code=True, local_files_only=True)
        self.loading = dict(loading_info=info, model_class=type(model).__name__,
                            parameter_count=sum(p.numel() for p in model.parameters()),
                            dtype=str(model.dtype), attention=model.config._attn_implementation,
                            quantization=False, cpu_offload=False,
                            image_processor=self.processor.image_processor.to_dict(),
                            generation_config=model.generation_config.to_dict())
        if self.model.generation_config.do_sample:
            raise ValueError('Pinned official demo expects native greedy generation config')

    def __call__(self, path, expression):
        with Image.open(path) as image:
            width, height = image.size
        query = PROMPT.format(expression=expression)
        messages = [
            # The official demo uses a string here. Transformers 4.57's
            # processor visual path iterates every message content, so the
            # equivalent text content block is required for this pinned API.
            {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a helpful assistant.'}]},
            {'role': 'user', 'content': [{'type': 'image', 'image': str(path)},
                                         {'type': 'text', 'text': query}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     return_dict=True, return_tensors='pt').to(self.device)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            # Exactly demo.py YoutuVL.infer defaults; native generate runs its
            # coordinate-ID postprocessor against img_input before decoding.
            generated = self.model.generate(**inputs, temperature=0.1, top_p=0.001,
                repetition_penalty=1.05, max_new_tokens=4096, img_input=str(path), use_crf=True)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        answer_ids = generated[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(answer_ids, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
        return dict(**parse_boxes(response), response=response, query=query,
                    original_size=[width, height], spatial_shapes=inputs['spatial_shapes'].tolist(),
                    processor_tensor_shapes={k: list(v.shape) for k, v in inputs.items() if torch.is_tensor(v)},
                    input_tokens=int(inputs.input_ids.shape[1]), output_tokens=int(answer_ids.shape[1]),
                    generation_seconds=elapsed,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
