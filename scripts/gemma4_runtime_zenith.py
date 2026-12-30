"""Official Gemma 4 image/text inference and native box_2d decoding.

Task template: Google's object-detection example, replacing the object names
with the entire original referring expression. This benchmark adaptation is
disclosed; Google has not published results on the three target datasets.
"""
import hashlib
import json
import math
import re
import time

import torch
from PIL import Image

PROMPT = 'detect {expression}, output only ```json'
DECODE = dict(max_new_tokens=512)
CHAT = dict(add_generation_prompt=True, enable_thinking=False)


def sample_seed(key, dataset, split, index, filename, caption):
    identity = json.dumps([2026, key, dataset, split, index, filename, caption], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], 'big')


def parse_boxes(response, width, height):
    # JSON only: do not accidentally parse coordinates mentioned in prose/reasoning.
    fenced = re.search(r'```(?:json)?\s*(.*?)\s*```', response, re.S)
    text = fenced.group(1).strip() if fenced else response.strip()
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return dict(pred_xyxy=None, candidate_boxes=[], raw_coordinate_fields=[],
                    parse_error='missing_or_malformed_json')
    items = [data] if isinstance(data, dict) else data
    if not isinstance(items, list):
        items = []
    fields, boxes = [], []
    for item in items:
        values = item.get('box_2d') if isinstance(item, dict) else None
        fields.append(values)
        valid = isinstance(values, list) and len(values) == 4
        if valid:
            valid = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) and 0 <= v <= 1000 for v in values)
        if valid:
            ymin, xmin, ymax, xmax = values
            valid = ymin < ymax and xmin < xmax
        boxes.append([xmin * width / 1000, ymin * height / 1000,
                      xmax * width / 1000, ymax * height / 1000] if valid else None)
    first = boxes[0] if boxes else None
    return dict(pred_xyxy=first, candidate_boxes=boxes, raw_coordinate_fields=fields,
                parse_error=None if first is not None else 'missing_or_invalid_first_box_2d')


class Runtime:
    def __init__(self, key, checkpoint, device):
        from transformers import AutoModelForMultimodalLM, AutoProcessor, GenerationConfig
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        # Checkpoint dtype="auto", unmodified architecture, one complete GPU copy.
        # No forced attention backend; Transformers selects the official default.
        model, info = AutoModelForMultimodalLM.from_pretrained(
            str(checkpoint), local_files_only=True, dtype='auto',
            device_map={'': str(self.device)}, output_loading_info=True)
        info = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
        bad = {k: info.get(k) for k in
               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if bad:
            raise RuntimeError(f'Official checkpoint did not load strictly: {bad}')
        self.model = model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        self.generation_config = GenerationConfig.from_pretrained(str(checkpoint), local_files_only=True)
        self.generation_config.max_new_tokens = DECODE['max_new_tokens']
        self.loading = dict(loading_info=info, model_class=type(model).__name__,
            parameter_count=sum(p.numel() for p in model.parameters()), dtype=str(model.dtype),
            attention=model.config._attn_implementation,
            text_attention=getattr(model.config.text_config, '_attn_implementation', None),
            quantization=False, cpu_offload=False,
            device_name=torch.cuda.get_device_name(self.device),
            cuda_runtime=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            image_processor=self.processor.image_processor.to_dict(),
            generation_config=self.generation_config.to_dict())

    def __call__(self, path, expression, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        query = PROMPT.format(expression=expression)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(self.device)
        with Image.open(path) as original:
            image = original.convert('RGB')
        width, height = image.size
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image}, {'type': 'text', 'text': query}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors='pt', **CHAT).to(self.device)
        torch.cuda.synchronize(self.device)
        preprocessed = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, generation_config=self.generation_config)
        torch.cuda.synchronize(self.device)
        finished = time.perf_counter()
        ids = generated[0, inputs['input_ids'].shape[1]:]
        raw = self.processor.decode(ids, skip_special_tokens=False)
        # Official parser excludes analysis/tool-call segments from final content.
        # Transformers 5.10.1's official API takes response and optional schema;
        # the model-card's newer prefix= argument is not part of this release.
        structured = self.processor.parse_response(raw)
        response = structured.get('content', '')
        if not isinstance(response, str):
            raise TypeError('Unexpected Gemma 4 official response schema')
        return dict(**parse_boxes(response, width, height), response=response,
            response_with_special_tokens=raw, structured_response=structured,
            query=query, seed=seed, original_size=[width, height],
            processor_tensor_shapes={k: list(v.shape) for k, v in inputs.items() if torch.is_tensor(v)},
            input_tokens=int(inputs['input_ids'].shape[1]), output_tokens=int(ids.shape[0]),
            image_token_count=int((inputs['input_ids'] == self.processor.tokenizer.image_token_id).sum()),
            preprocessing_seconds=preprocessed-started, generation_seconds=finished-preprocessed,
            preprocessing_and_generation_seconds=finished-started,
            sample_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            sample_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
