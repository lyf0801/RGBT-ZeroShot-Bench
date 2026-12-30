"""Frozen RGB+thermal feature sum for the official Vision-R1 Qwen2.5-VL path."""
from pathlib import Path
import random
import threading

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints/vision-r1"


def repeated_thermal(image):
    array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., 0]
    if array.dtype != np.uint8 or array.ndim != 2:
        raise ValueError(f"Expected uint8 single-channel thermal image, got {array.dtype}/{array.shape}")
    return Image.fromarray(np.repeat(array[..., None], 3, axis=2))


class Runtime:
    def __init__(self, device="cuda:0"):
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        random.seed(20)
        np.random.seed(20)
        torch.manual_seed(20)
        torch.cuda.manual_seed_all(20)
        self.processor = AutoProcessor.from_pretrained(
            CHECKPOINT, use_fast=True, min_pixels=28 * 28,
            max_pixels=12800 * 28 * 28, local_files_only=True)
        self.model, self.loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            CHECKPOINT, torch_dtype="auto", device_map={"": str(self.device)},
            local_files_only=True, output_loading_info=True)
        if any(self.loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Strict Vision-R1 checkpoint load failed: {self.loading}")
        self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):
            raise RuntimeError("Vision-R1 has unresolved meta parameters")
        core = self.model.model
        if core.visual.config._attn_implementation != self.model.config._attn_implementation:
            raise RuntimeError("Vision and language attention implementations differ")
        self.lock = threading.Lock()
        self.last_fusion_audit = None

    def _inputs(self, image, expression):
        message = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": expression},
        ]}]
        text = self.processor.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(message)
        inputs = self.processor(
            text=[text], images=images, videos=videos, padding=True,
            return_tensors="pt").to(self.device)
        return inputs, text

    @torch.inference_mode()
    def __call__(self, rgb_image, thermal_image, prompt, generate=True):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent/reentrant Vision-R1 RGB-T request")
        core = self.model.model
        original = core.get_image_features
        audit = {"rgb_encoder_calls": 0, "thermal_encoder_calls": 0,
                 "fusion_calls": 0, "language_prefill_calls": 0}
        state = {}
        handles = []
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):
                raise RuntimeError("Frozen eval model required")
            rgb = rgb_image.convert("RGB")
            thermal = repeated_thermal(thermal_image)
            if rgb.size != thermal.size:
                raise ValueError(f"RGB/T geometry differs: {rgb.size} vs {thermal.size}")
            a, rendered_prompt = self._inputs(rgb, prompt)
            b, rendered_t_prompt = self._inputs(thermal, prompt)
            if rendered_prompt != rendered_t_prompt or set(a) != set(b):
                raise ValueError("RGB/T processor prompt or fields differ")
            for key in set(a) - {"pixel_values"}:
                if not torch.equal(a[key], b[key]):
                    raise ValueError(f"RGB/T processor metadata differs at {key}")

            def fused_features(pixel_values, image_grid_thw=None, **kwargs):
                if audit["fusion_calls"] or not torch.equal(pixel_values, a.pixel_values):
                    raise RuntimeError("Unexpected/repeated Vision-R1 visual feature call")
                if not torch.equal(image_grid_thw, a.image_grid_thw):
                    raise RuntimeError("RGB image grid changed before fusion")
                feature_a = original(a.pixel_values, a.image_grid_thw, **kwargs)[0]
                feature_b = original(b.pixel_values, b.image_grid_thw, **kwargs)[0]
                if feature_a.shape != feature_b.shape or feature_a.dtype != feature_b.dtype:
                    raise RuntimeError("Native RGB/T visual feature shapes or dtypes differ")
                fused = feature_a + feature_b
                if not torch.isfinite(fused).all():
                    raise RuntimeError("Non-finite RGB+T feature sum")
                state["fused"] = fused
                audit.update(rgb_encoder_calls=1, thermal_encoder_calls=1,
                             fusion_calls=1, raw_sum_exact=torch.equal(fused, feature_a + feature_b),
                             feature_shape=list(fused.shape), feature_dtype=str(fused.dtype),
                             image_grid_thw=a.image_grid_thw.cpu().tolist())
                return (fused,)

            def verify_language_prefill(module, args, kwargs):
                hidden = kwargs.get("inputs_embeds")
                if hidden is None or hidden.shape[1] != a.input_ids.shape[1]:
                    return
                mask = a.input_ids == self.model.config.image_token_id
                expected = self.model.get_input_embeddings()(a.input_ids).clone()
                expected[mask] = state["fused"].to(expected.dtype)
                if not torch.equal(hidden, expected):
                    raise RuntimeError("Fused features did not reach native Vision-R1 image-token slots")
                state["expected_language_input"] = expected
                audit["language_prefill_calls"] += 1
                audit["language_input_exact"] = True
                audit["text_slots_unchanged"] = torch.equal(hidden[~mask], expected[~mask])

            core.get_image_features = fused_features
            handle = core.language_model.register_forward_pre_hook(verify_language_prefill, with_kwargs=True)
            handles.append(handle)
            if generate:
                output = self.model.generate(**a, use_cache=True, max_new_tokens=1024)
                ids = output[:, a.input_ids.shape[1]:]
                response = self.processor.batch_decode(
                    ids, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)[0]
            else:
                with torch.inference_mode():
                    self.model(**a, use_cache=False)
                response = ""
            if audit["rgb_encoder_calls"] != 1 or audit["thermal_encoder_calls"] != 1 or audit["fusion_calls"] != 1:
                raise RuntimeError(f"Expected one RGB/T encode and sum: {audit}")
            if audit["language_prefill_calls"] < 1 or not audit["text_slots_unchanged"]:
                raise RuntimeError(f"Fusion consumer was not verified: {audit}")
            patch = int(self.processor.image_processor.patch_size)
            grid = a.image_grid_thw[0]
            self.last_fusion_audit = audit
            return {"response": response, "actual_chat_prompt": rendered_prompt,
                    "input_ids_shape": list(a.input_ids.shape),
                    "pixel_values_shape": list(a.pixel_values.shape),
                    "input_width": int(grid[2]) * patch,
                    "input_height": int(grid[1]) * patch,
                    "fusion_audit": audit}
        finally:
            for handle in handles:
                handle.remove()
            core.get_image_features = original
            self.lock.release()
