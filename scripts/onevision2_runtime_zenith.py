"""Official OV2 image API; official REC framework adapted to OV2 native units.

The checkpoint's image preprocessing and greedy image-demo decoding stay exact.
The REC task template is from the authors' lmms-eval branch, utils_rec.py,
with its 0-1 clause replaced by OV2's published quantized VG/COCO units.
No score-dependent prompt/coordinate switching and no target-data tuning.
"""
import hashlib
import json
import re
import time

import torch
from PIL import Image

PROMPTS = {'onevision2': (
    'Bounding box coordinates are specified in the format (top-left x, top-left y, bottom-right x, bottom-right y). '
    'All values are integers bounded between 0 and 1000. '
    'Please provide the bounding box coordinate of the region this sentence describes: {expression}')}
DECODE = {'onevision2': dict(max_new_tokens=256, do_sample=False, num_beams=1, use_cache=True)}
# Native training uses square brackets; allow the same four-field tuple in
# parentheses because the official framework describes its format that way.
# Fixed scale 1000, never guessed from the output or GT.
VECTOR = re.compile(r'[\[(]\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\s*[\])]')


def sample_seed(key, dataset, split, index, filename, caption):
    identity = json.dumps([2026, key, dataset, split, index, filename, caption], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], 'big')


def parse_boxes(response, width, height):
    fields = [[float(x) for x in match.groups()] for match in VECTOR.finditer(response)]
    boxes = []
    for values in fields:
        valid = all(0 <= v <= 1000 for v in values) and values[0] < values[2] and values[1] < values[3]
        boxes.append([values[0]*width/1000, values[1]*height/1000,
                      values[2]*width/1000, values[3]*height/1000] if valid else None)
    first = boxes[0] if boxes else None
    return dict(pred_xyxy=first, candidate_boxes=boxes, raw_coordinate_fields=fields,
                parse_error=None if first is not None else 'missing_or_invalid_first_normalized_box')


class Runtime:
    def __init__(self, key, checkpoint, device):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        model, info = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), trust_remote_code=True, local_files_only=True,
            dtype=torch.bfloat16, device_map={'': str(self.device)},
            attn_implementation='flash_attention_2', output_loading_info=True)
        info = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
        bad = {k: info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if bad:
            raise RuntimeError(f'Official checkpoint did not load strictly: {bad}')
        self.model = model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), trust_remote_code=True, local_files_only=True)
        self.loading = dict(loading_info=info, model_class=type(model).__name__,
            parameter_count=sum(p.numel() for p in model.parameters()), dtype=str(model.dtype),
            attention=model.config._attn_implementation, quantization=False, cpu_offload=False,
            image_processor=self.processor.image_processor.to_dict(),
            generation_config=model.generation_config.to_dict())

    def __call__(self, path, expression, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        query = PROMPTS['onevision2'].format(expression=expression)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(self.device)
        with Image.open(path) as original:
            image = original.convert('RGB')
        width, height = image.size
        messages = [{'role': 'user', 'content': [
            {'type': 'image'}, {'type': 'text', 'text': query}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors='pt', padding=True)
        inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        # Same compatibility handling as the authors' OV2 lmms-eval wrapper.
        inputs.pop('mm_token_type_ids', None)
        torch.cuda.synchronize(self.device)
        preprocessed = time.perf_counter()
        tokenizer = self.processor.tokenizer
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **DECODE['onevision2'],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        torch.cuda.synchronize(self.device)
        finished = time.perf_counter()
        ids = generated[:, inputs['input_ids'].shape[1]:]
        raw = tokenizer.batch_decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        response = tokenizer.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return dict(**parse_boxes(response, width, height), response=response, response_with_special_tokens=raw,
            query=query, seed=seed, original_size=[width, height],
            processor_tensor_shapes={k: list(v.shape) for k, v in inputs.items() if torch.is_tensor(v)},
            image_grid_thw=inputs['image_grid_thw'].tolist() if 'image_grid_thw' in inputs else None,
            input_tokens=int(inputs['input_ids'].shape[1]), output_tokens=int(ids.shape[1]),
            preprocessing_seconds=preprocessed-started, generation_seconds=finished-preprocessed,
            preprocessing_and_generation_seconds=finished-started,
            sample_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            sample_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
