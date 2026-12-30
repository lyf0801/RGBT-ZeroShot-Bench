"""Pinned CogAgent-chat caption2box, with both official visual branches."""
import math
import re
import time

import torch
from PIL import Image

PROMPT = "Can you point out {expression} in the image and provide the bounding boxes of their location?"
BOX_PATTERN = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def parse_boxes(response, width, height):
    """Official normalized xyxy units; select first emitted box without GT."""
    normalized = [list(map(float, values)) for values in BOX_PATTERN.findall(response)]
    candidates = [[b[0]*width/1000, b[1]*height/1000, b[2]*width/1000, b[3]*height/1000]
                  for b in normalized]
    first = normalized[0] if normalized else None
    valid = (first is not None and all(math.isfinite(v) and 0 <= v <= 1000 for v in first)
             and first[0] < first[2] and first[1] < first[3])
    return dict(pred_xyxy=candidates[0] if valid else None, candidate_boxes=candidates,
                normalized_boxes=normalized, parse_error=None if valid else "missing_or_invalid_first_box")


class Runtime:
    def __init__(self, checkpoint, device, root):
        from pathlib import Path
        from transformers import AutoModelForCausalLM, LlamaTokenizer
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.tokenizer = LlamaTokenizer.from_pretrained(
            str(Path(root)/"checkpoints/vicuna-7b-v1.5-tokenizer"), local_files_only=True)
        self.model, info = AutoModelForCausalLM.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            trust_remote_code=True, local_files_only=True, output_loading_info=True)
        bad = {k: info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(k)}
        if bad:
            raise RuntimeError(f"Official CogAgent checkpoint loading mismatch: {bad}")
        self.model = self.model.to(self.device).eval().requires_grad_(False)
        config = self.model.config
        if (config.vision_config["image_size"], config.cross_image_size, config.template_version) != (224, 1120, "chat"):
            raise ValueError("Expected pinned CogAgent-chat 224/1120 configuration")
        self.loading = dict(loading_info=info, model_class=type(self.model).__name__,
                            dtype="bfloat16", quantization=None, template_version="chat",
                            visual_sizes=[224, 1120], parameter_count=sum(p.numel() for p in self.model.parameters()))
        torch.cuda.reset_peak_memory_stats(self.device)

    def __call__(self, path, expression):
        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        query = PROMPT.format(expression=expression)
        conversation = self.model.build_conversation_input_ids(
            self.tokenizer, query=query, history=[], images=[image], template_version="chat")
        low, high = conversation["images"][0], conversation["cross_images"][0]
        if list(low.shape) != [3, 224, 224] or list(high.shape) != [3, 1120, 1120]:
            raise RuntimeError(f"Unexpected actual visual tensors: {low.shape}, {high.shape}")
        inputs = {k: conversation[k].unsqueeze(0).to(self.device)
                  for k in ("input_ids", "token_type_ids", "attention_mask")}
        inputs["images"] = [[low.to(self.device, dtype=torch.bfloat16)]]
        inputs["cross_images"] = [[high.to(self.device, dtype=torch.bfloat16)]]
        length = inputs["input_ids"].shape[1]
        extra = dict(query=query, processor_image_shapes=[list(low.shape), list(high.shape)], input_tokens=length)
        if length >= 2048:
            return dict(pred_xyxy=None, candidate_boxes=[], normalized_boxes=[], raw_answer="",
                        parse_error="input_reaches_official_2048_context_limit", output_tokens=0, **extra)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_length=2048, temperature=0.9, do_sample=False)
        torch.cuda.synchronize(self.device)
        answer = self.tokenizer.decode(ids[0, length:], skip_special_tokens=False)
        # Match official demo: remove EOS suffix, retain raw decoding separately.
        response = answer.split("</s>")[0]
        return dict(**parse_boxes(response, width, height), raw_answer=answer, response=response,
                    output_tokens=ids.shape[1]-length, generation_seconds=time.perf_counter()-started,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device), **extra)
