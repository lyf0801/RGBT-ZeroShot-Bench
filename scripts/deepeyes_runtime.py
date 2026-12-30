"""Isolated aligned REC adapter. No author-published REC prompt is claimed.
Native model/processor loading retained from the protected legacy runtime.
"""
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image

from rec_prompts_and_boxes import TASK_TEMPLATE, json_boxes, task_prompt
PROMPT = TASK_TEMPLATE
MAX_NEW_TOKENS = 1024


def parse_boxes(text, width, height, input_width, input_height):
    return json_boxes(text, width, height, input_width, input_height)

class Runtime:
    def __init__(self, checkpoint, device, root=None):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), use_fast=False, local_files_only=True)
        # Processor's multimodal template is shipped as chat_template.json;
        # the tokenizer template alone is a text/tool template in this checkpoint.
        template = json.loads((Path(checkpoint) / 'chat_template.json').read_text())['chat_template']
        if self.processor.chat_template != template:
            raise ValueError('Native DeepEyes multimodal chat template was not loaded')
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype='auto', attn_implementation='flash_attention_2',
            device_map={'': str(self.device)}, local_files_only=True, output_loading_info=True)
        bad = {k: info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if bad:
            raise RuntimeError(f'DeepEyes checkpoint did not load strictly: {bad}')
        self.model = model.eval().requires_grad_(False)
        self.loading = dict(loading_info=info, model_class=type(model).__name__,
                            parameter_count=sum(p.numel() for p in model.parameters()),
                            dtype=str(model.dtype), attention=model.config._attn_implementation,
                            quantization=False, cpu_offload=False,
                            image_processor=self.processor.image_processor.to_dict(),
                            protocol='benchmark adaptation of the DeepEyes direct REC API; not the V* crop-agent evaluation')

    def __call__(self, path, expression):
        with Image.open(path) as source:
            image = source.convert('RGB')
        width, height = image.size
        query = task_prompt(expression)
        messages = [{'role': 'user', 'content': [{'type': 'text', 'text': query}, {'type': 'image', 'image': str(path)}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], padding=True, return_tensors='pt').to(self.device)
        grid = inputs['image_grid_thw'][0]
        patch = self.processor.image_processor.patch_size
        input_height, input_width = int(grid[1]) * patch, int(grid[2]) * patch
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                            do_sample=False, num_beams=1, use_cache=True)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        answer_ids = generated[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(answer_ids, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
        return dict(**parse_boxes(response, width, height, input_width, input_height),
                    response=response, query=query, rendered_chat_prompt=prompt, original_size=[width, height],
                    processed_size=[input_width, input_height], image_grid_thw=inputs['image_grid_thw'].tolist(),
                    processor_tensor_shapes={k: list(v.shape) for k, v in inputs.items() if torch.is_tensor(v)},
                    input_tokens=int(inputs.input_ids.shape[1]), output_tokens=int(answer_ids.shape[1]),
                    truncated=int(answer_ids[0, -1]) != self.model.generation_config.eos_token_id if answer_ids.shape[1] else True,
                    generation_seconds=elapsed,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
