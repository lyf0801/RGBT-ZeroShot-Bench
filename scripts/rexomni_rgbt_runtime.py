"""Rex-Omni RGB-T adapter: frozen native visual features, raw RGB+T sum."""
import hashlib
import math
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import smart_resize

from rex_omni import RexOmniWrapper
from rex_omni.parser import parse_prediction
from rex_omni.tasks import TaskType

ROOT = Path(__file__).resolve().parents[1]
GENERATION = dict(max_tokens=512, temperature=0.0, top_p=1.0, top_k=0,
                  repetition_penalty=1.05)


def gt_box(record):
    x, y, w, h = map(int, record[2])
    return [x, y, x + w, y + h]


def first_box(parsed, width, height):
    boxes = [item["coords"] for entries in parsed.values()
             for item in entries if item.get("type") == "box"]
    if not boxes:
        return None, boxes, "no_native_box"
    values = [float(v) for v in boxes[0]]
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        return None, boxes, "invalid_first_native_box"
    values = [max(0.0, min(float(width if i % 2 == 0 else height), value))
              for i, value in enumerate(values)]
    if values[0] >= values[2] or values[1] >= values[3]:
        return None, boxes, "degenerate_first_native_box"
    return values, boxes, None


class Runtime:
    def __init__(self, model_path, device):
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        self.wrapper = RexOmniWrapper(
            str(model_path), backend="transformers", **GENERATION,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": str(self.device)})
        self.model = self.wrapper.model
        self.processor = self.wrapper.processor
        self.model.eval().requires_grad_(False)
        self.core = self.model.model
        self.original_get_image_features = self.core.get_image_features
        if not callable(self.original_get_image_features):
            raise TypeError("Rex-Omni Qwen2.5-VL core lacks get_image_features")
        self.lock = threading.Lock()
        self.last_audit = None
        self.capture = False
        self.captured = None
        self.signature = self._signature()
        if (len(self.core.visual.blocks) != 32 or self.core.visual.spatial_merge_size != 2
                or self.core.visual.config.patch_size != 14
                or self.core.visual.fullatt_block_indexes != [7, 15, 23, 31]):
            raise ValueError("Unexpected Rex-Omni native visual architecture")

    def _signature(self):
        return tuple((name, id(p), p._version, tuple(p.shape), p.dtype, p.device,
                      p.requires_grad) for name, p in self.model.named_parameters())

    def _messages(self, image, expression):
        prompt = self.wrapper._generate_prompt(
            task=TaskType.DETECTION,
            categories=[expression], image_width=image.width,
            image_height=image.height)
        resized_h, resized_w = smart_resize(
            image.height, image.width, 28,
            min_pixels=self.wrapper.min_pixels, max_pixels=self.wrapper.max_pixels)
        return ([
            {"role": "system", "content": self.wrapper.system_prompt},
            {"role": "user", "content": [
                {"type": "image", "image": image,
                 "resized_height": resized_h, "resized_width": resized_w},
                {"type": "text", "text": prompt},
            ]},
        ], prompt)

    def _inputs(self, image, expression):
        messages, prompt = self._messages(image, expression)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt").to(self.device)
        return inputs, prompt, text

    @torch.inference_mode()
    def native(self, image, expression):
        """Unmodified author wrapper, used by isolated regression checks."""
        return self.wrapper.inference(images=[image], task="detection", categories=[[expression]])[0]

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_image, expression):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent Rex-Omni request on one replica")
        had_override = "get_image_features" in self.core.__dict__
        previous_override = self.core.__dict__.get("get_image_features")
        handles = []
        try:
            if self.model.training or self._signature() != self.signature:
                raise RuntimeError("Rex-Omni frozen parameter signature changed")
            if not isinstance(expression, str) or not expression.strip():
                raise ValueError("Nonempty verbatim expression required")
            with Image.open(rgb_path) as source:
                rgb = source.convert("RGB")
            if thermal_image.mode != "RGB" or thermal_image.size != rgb.size:
                raise ValueError("Thermal image must be repeated-channel RGB with RGB geometry")
            t_array = np.asarray(thermal_image)
            if t_array.dtype != np.uint8 or not (
                    np.array_equal(t_array[..., 0], t_array[..., 1])
                    and np.array_equal(t_array[..., 0], t_array[..., 2])):
                raise ValueError("Thermal channels must be the stored uint8 first channel repeated3")
            rgb_inputs, prompt, chat = self._inputs(rgb, expression)
            thermal_inputs, thermal_prompt, thermal_chat = self._inputs(thermal_image, expression)
            if prompt != thermal_prompt or chat != thermal_chat:
                raise ValueError("RGB/T native chat prompt differs")
            if set(rgb_inputs) != set(thermal_inputs):
                raise ValueError("RGB/T native processor field sets differ")
            for key in set(rgb_inputs) - {"pixel_values"}:
                if not torch.equal(rgb_inputs[key], thermal_inputs[key]):
                    raise ValueError("RGB/T native text/grid metadata differs: " + key)
            if rgb_inputs.pixel_values.shape != thermal_inputs.pixel_values.shape:
                raise ValueError("RGB/T native patch layouts differ")
            thermal_features = self.original_get_image_features(
                thermal_inputs.pixel_values, thermal_inputs.image_grid_thw)
            state = {"rgb_calls": 0, "thermal_calls": 1, "fusion_calls": 0,
                     "language_prefill_calls": 0, "decoder_prefill_calls": 0}
            tensors = {}
            positions, _ = self.core.get_rope_index(
                rgb_inputs.input_ids, rgb_inputs.image_grid_thw, None,
                attention_mask=rgb_inputs.attention_mask)
            text_positions = (rgb_inputs.attention_mask.long().cumsum(-1) - 1).masked_fill(
                rgb_inputs.attention_mask == 0, 1)
            expected_positions = torch.cat([text_positions[None], positions], dim=0)

            def fused_features(pixel_values, image_grid_thw=None):
                if state["rgb_calls"] or state["fusion_calls"]:
                    raise RuntimeError("Repeated Rex-Omni visual prefill")
                if not torch.equal(pixel_values, rgb_inputs.pixel_values):
                    raise ValueError("Generation changed native RGB pixels")
                if not torch.equal(image_grid_thw, rgb_inputs.image_grid_thw):
                    raise ValueError("Generation changed native RGB image grid")
                rgb_features = self.original_get_image_features(
                    pixel_values, image_grid_thw)
                if len(rgb_features) != 1 or len(thermal_features) != 1:
                    raise ValueError("Expected one visual feature sequence per modality")
                a, b = rgb_features[0], thermal_features[0]
                if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                    raise ValueError("RGB/T native visual feature layout differs")
                fused = a + b
                if not torch.isfinite(fused).all():
                    raise ValueError("Non-finite RGB-T feature sum")
                state.update(rgb_calls=1, fusion_calls=1, feature_shape=list(fused.shape),
                             feature_dtype=str(fused.dtype),
                             raw_sum_exact=bool(torch.equal(fused, a + b)))
                tensors["fused"] = fused
                if self.capture:
                    tensors.update(rgb_features=a.clone(), thermal_features=b.clone())
                return (fused,)

            def check_language(module, args, kwargs):
                hidden = kwargs.get("inputs_embeds")
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    return
                expected = self.model.get_input_embeddings()(rgb_inputs.input_ids).clone()
                image_mask = rgb_inputs.input_ids == self.model.config.image_token_id
                expected[image_mask] = tensors["fused"].to(expected.dtype)
                if (not torch.equal(hidden, expected)
                        or not torch.equal(kwargs["position_ids"], expected_positions)
                        or not torch.equal(kwargs["attention_mask"], rgb_inputs.attention_mask)):
                    raise ValueError("Actual language fused features/text/mRoPE/mask differ")
                cache = kwargs.get("past_key_values")
                if cache is None or cache.get_seq_length() != 0 or not kwargs.get("use_cache"):
                    raise ValueError("Native language prefill cache differs")
                state.update(language_prefill_calls=state["language_prefill_calls"] + 1,
                             actual_language_inputs_exact=True,
                             native_mrope_exact=True, native_attention_mask_exact=True)
                tensors["expected_language"] = expected
                if self.capture:
                    tensors.update(language_inputs=hidden.clone(), position_ids=kwargs["position_ids"].clone())

            def check_decoder(module, args, kwargs):
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    return
                if not torch.equal(hidden, tensors["expected_language"]):
                    raise ValueError("Actual first language decoder did not consume fused tokens")
                state.update(decoder_prefill_calls=state["decoder_prefill_calls"] + 1,
                             actual_first_decoder_inputs_exact=True)

            self.core.get_image_features = fused_features
            handles.append(self.core.language_model.register_forward_pre_hook(check_language, with_kwargs=True))
            handles.append(self.core.language_model.layers[0].register_forward_pre_hook(check_decoder, with_kwargs=True))
            generated = self.model.generate(
                **rgb_inputs, max_new_tokens=self.wrapper.max_tokens,
                temperature=self.wrapper.temperature, top_p=self.wrapper.top_p,
                top_k=self.wrapper.top_k, repetition_penalty=self.wrapper.repetition_penalty,
                do_sample=self.wrapper.temperature > 0,
                pad_token_id=self.processor.tokenizer.eos_token_id)
            for key in ("rgb_calls", "thermal_calls", "fusion_calls", "language_prefill_calls", "decoder_prefill_calls"):
                if state[key] != 1:
                    raise ValueError("Unexpected Rex-Omni fusion/consumer count: " + str(state))
            if self._signature() != self.signature:
                raise RuntimeError("Rex-Omni frozen parameters changed during inference")
            token_ids = generated[:, rgb_inputs.input_ids.shape[1]:]
            raw = self.processor.batch_decode(
                token_ids, skip_special_tokens=self.wrapper.skip_special_tokens,
                clean_up_tokenization_spaces=False)[0]
            parsed = parse_prediction(raw, rgb.width, rgb.height, "detection")
            pred, boxes, error = first_box(parsed, rgb.width, rgb.height)
            audit = dict(state, operator="F_RGB + F_T; no divide by two",
                          frozen_weights=True, one_text_stream=True,
                          image_grid_thw=rgb_inputs.image_grid_thw.tolist(),
                          pixel_values_shape=list(rgb_inputs.pixel_values.shape),
                          prompt=prompt, system=self.wrapper.system_prompt,
                          generation=GENERATION, response_tokens=int(token_ids.shape[1]))
            self.last_audit = audit
            if self.capture:
                tensors.update(rgb_inputs=rgb_inputs, thermal_inputs=thermal_inputs)
                self.captured = tensors
            return dict(pred_xyxy=pred, all_canvas_boxes=boxes, parse_error=error,
                        raw_answer=raw, prompt=prompt, actual_chat_prompt=chat,
                        width=rgb.width, height=rgb.height,
                        image_grid_thw=rgb_inputs.image_grid_thw.tolist(),
                        response_token_ids=token_ids[0].cpu().tolist(),
                        num_output_tokens=int(token_ids.shape[1]),
                        input_tokens=int(rgb_inputs.input_ids.shape[1]),
                        rgb_pixels_sha256=hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest(),
                        thermal_pixels_sha256=hashlib.sha256(np.asarray(thermal_image).tobytes()).hexdigest(),
                        fusion_audit=audit)
        finally:
            for handle in handles:
                handle.remove()
            if had_override:
                self.core.get_image_features = previous_override
            else:
                self.core.__dict__.pop("get_image_features", None)
            self.lock.release()
