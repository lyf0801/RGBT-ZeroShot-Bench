"""Frozen VisionReasoner visual-token RGB-T addition before native Qwen2.5-VL decode."""
import math
import threading

import numpy as np
import torch
from PIL import Image as PILImage

from visionreasoner_runtime_zenith import official_core


class Runtime:
    def __init__(self, checkpoint, device, root):
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("VisionReasoner RGB-T requires an explicit CUDA device")
        torch.cuda.set_device(self.device)
        self.root = root
        self.process_vision_info = process_vision_info
        self.core = official_core(root)
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", device_map=str(self.device),
            local_files_only=True, output_loading_info=True)
        bad = {key: info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key)}
        if bad:
            raise RuntimeError(f"Checkpoint did not load strictly: {bad}")
        self.model = model.eval().requires_grad_(False)
        self.core.reasoning_model = self.model
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), local_files_only=True, padding_side="left", use_fast=False)
        self.core.processor = self.processor
        vision = self.model.model.visual
        if vision.spatial_merge_size != 2:
            raise ValueError("Pinned native Qwen2.5-VL spatial merger changed")
        self.loading = dict(checkpoint=str(checkpoint), loading_info=info,
                            dtype="bfloat16", attention="flash_attention_2",
                            implementation="official VisionReasoner detector and parser; frozen native visual feature addition")
        self.lock = threading.Lock()
        self.last_fusion_audit = {}

    def _inputs(self, image, expression):
        original_width, original_height = image.size
        resized = image.resize((self.core.resize_size, self.core.resize_size), PILImage.BILINEAR)
        template = self.core.DETECTION_TEMPLATE
        formatted = template.format(
            Question=expression.lower().strip('."?!'),
            Answer='[{"bbox_2d": [10,100,200,210], "point_2d": [30,110]}, '
                   '{"bbox_2d": [225,296,706,786], "point_2d": [302,410]}]')
        message = [{"role": "user", "content": [
            {"type": "image", "image": resized},
            {"type": "text", "text": formatted},
        ]}]
        text = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self.process_vision_info([message])
        if video_inputs:
            raise ValueError("Unexpected video input in static REC")
        inputs = self.processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
        return inputs.to(self.device), (original_width, original_height)

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_rgb, expression):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("VisionReasoner RGB-T runtime is not reentrant")
        inner = self.model.model
        existed = "get_image_features" in inner.__dict__
        previous = inner.__dict__.get("get_image_features")
        native = inner.get_image_features
        try:
            with PILImage.open(rgb_path) as src:
                rgb = src.convert("RGB")
            thermal = PILImage.fromarray(thermal_rgb, mode="RGB")
            if rgb.size != thermal.size:
                raise ValueError(f"RGB/T geometry mismatch: {rgb.size} vs {thermal.size}")
            if thermal_rgb.dtype != np.uint8 or thermal_rgb.ndim != 3 or thermal_rgb.shape[2] != 3:
                raise ValueError("Thermal must be stored uint8 channel repeated to RGB")
            if not (np.array_equal(thermal_rgb[..., 0], thermal_rgb[..., 1]) and
                    np.array_equal(thermal_rgb[..., 0], thermal_rgb[..., 2])):
                raise ValueError("Thermal RGB channels are not exact copies")

            rgb_inputs, (width, height) = self._inputs(rgb, expression)
            t_inputs, _ = self._inputs(thermal, expression)
            if not torch.equal(rgb_inputs.input_ids, t_inputs.input_ids):
                raise ValueError("Native RGB/T prompt tokens differ")
            if not torch.equal(rgb_inputs.image_grid_thw, t_inputs.image_grid_thw):
                raise ValueError("Native RGB/T visual grids differ")
            if rgb_inputs.pixel_values.shape != t_inputs.pixel_values.shape:
                raise ValueError("Native RGB/T pixel tensor shapes differ")
            thermal_features = native(t_inputs.pixel_values, t_inputs.image_grid_thw)
            state = {"rgb_encoder_calls": 0, "thermal_encoder_calls": 0, "fusion_calls": 0}

            def fused_features(pixel_values, image_grid_thw=None):
                if state["fusion_calls"]:
                    raise RuntimeError("Unexpected repeated native visual prefill")
                if not torch.equal(image_grid_thw, rgb_inputs.image_grid_thw):
                    raise ValueError("RGB visual grid changed before language prefill")
                rgb_features = native(pixel_values, image_grid_thw)
                state["rgb_encoder_calls"] += 1
                state["thermal_encoder_calls"] += 1
                if len(rgb_features) != 1 or len(thermal_features) != 1:
                    raise ValueError("Expected one native visual sequence per modality")
                a, b = rgb_features[0], thermal_features[0]
                if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                    raise ValueError("Native RGB/T visual feature layouts differ")
                fused = a + b
                if not torch.isfinite(fused).all():
                    raise ValueError("Non-finite RGB-T visual feature sum")
                state["fusion_calls"] += 1
                state.update(raw_sum_exact=torch.equal(fused, a + b),
                             feature_shape=list(fused.shape), feature_dtype=str(fused.dtype),
                             image_grid_thw=image_grid_thw.tolist())
                return (fused,)

            inner.get_image_features = fused_features
            generated = self.model.generate(
                **rgb_inputs, use_cache=True, max_new_tokens=2048, do_sample=False)
            if state["fusion_calls"] != 1:
                raise RuntimeError(f"Expected one native fused visual prefill: {state}")
            trimmed = [out[len(inp):] for inp, out in zip(rgb_inputs.input_ids, generated)]
            raw = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            x_factor, y_factor = width / self.core.resize_size, height / self.core.resize_size
            boxes, points, thinking, answer = self.core.extract_bbox_points_think(raw, x_factor, y_factor)
            first = boxes[0] if boxes else None
            valid = (isinstance(first, list) and len(first) == 4 and
                     all(math.isfinite(value) for value in first) and
                     first[0] < first[2] and first[1] < first[3])
            self.last_fusion_audit = state
            return dict(pred_xyxy=first if valid else None, candidate_boxes=boxes,
                        points=points, response=raw, thinking=thinking,
                        native_answer=answer, parse_error=None if valid else "invalid_first_native_box",
                        processed_size=[self.core.resize_size, self.core.resize_size],
                        fusion="A+B", fusion_audit=state,
                        prompt=self.core.DETECTION_TEMPLATE.format(
                            Question=expression.lower().strip('."?!'),
                            Answer='[{"bbox_2d": [10,100,200,210], "point_2d": [30,110]}, '
                                   '{"bbox_2d": [225,296,706,786], "point_2d": [302,410]}]'))
        finally:
            if existed:
                inner.get_image_features = previous
            else:
                inner.__dict__.pop("get_image_features", None)
            self.lock.release()

