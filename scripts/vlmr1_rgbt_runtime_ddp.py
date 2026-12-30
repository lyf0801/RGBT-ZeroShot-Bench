"""Frozen VLM-R1 Qwen2.5-VL visual-token addition before the native REC decoder."""
import threading
import re

import numpy as np
import torch

from evaluate_vlmr1 import PROMPT, decode_boxes


def author_prompt(expression):
    # Exact existing RGB/T template: always append the literal terminal period.
    return PROMPT.format(expression=expression)


class Runtime:
    def __init__(self, checkpoint, device):
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("VLM-R1 RGB-T requires CUDA")
        torch.cuda.set_device(self.device)
        self.process_vision_info = process_vision_info
        self.model, self.loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16, device_map={"": str(self.device)},
            local_files_only=True, output_loading_info=True, attn_implementation="sdpa")
        if any(self.loading.get(key) for key in
               ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Strict VLM-R1 checkpoint loading failed: {self.loading}")
        self.model.eval().requires_grad_(False)
        if any(param.is_meta for param in self.model.parameters()):
            raise ValueError("Unresolved VLM-R1 model parameters")
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), local_files_only=True, use_fast=False)
        self.lock = threading.Lock()
        self.last_fusion_audit = {}

    def _inputs(self, image, expression):
        prompt = author_prompt(expression)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos,
            padding=True, padding_side="left", return_tensors="pt").to(self.device)
        return inputs, prompt, text

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_rgb, expression):
        from PIL import Image

        if not self.lock.acquire(blocking=False):
            raise RuntimeError("VLM-R1 RGB-T runtime is not reentrant")
        core = self.model.model
        native_get = core.get_image_features
        had_override = "get_image_features" in core.__dict__
        previous_override = core.__dict__.get("get_image_features")
        handles = []
        try:
            with Image.open(rgb_path) as source:
                rgb = source.convert("RGB")
            if thermal_rgb.dtype != np.uint8 or thermal_rgb.shape != (rgb.height, rgb.width, 3):
                raise ValueError("Thermal input must be original-size uint8 HWC RGB")
            if not (np.array_equal(thermal_rgb[..., 0], thermal_rgb[..., 1]) and
                    np.array_equal(thermal_rgb[..., 0], thermal_rgb[..., 2])):
                raise ValueError("Thermal channels must be exact copies of stored channel zero")
            thermal = Image.fromarray(thermal_rgb, mode="RGB")
            rgb_inputs, prompt, chat = self._inputs(rgb, expression)
            t_inputs, t_prompt, t_chat = self._inputs(thermal, expression)
            if prompt != t_prompt or chat != t_chat or not torch.equal(rgb_inputs.input_ids, t_inputs.input_ids):
                raise ValueError("Paired VLM-R1 prompt/token sequences differ")
            if not torch.equal(rgb_inputs.image_grid_thw, t_inputs.image_grid_thw):
                raise ValueError("Paired VLM-R1 visual grids differ")
            if rgb_inputs.pixel_values.shape != t_inputs.pixel_values.shape:
                raise ValueError("Paired VLM-R1 pixel tensor shapes differ")

            t_features = native_get(t_inputs.pixel_values, t_inputs.image_grid_thw)
            state = {"rgb_encoder_calls": 0, "thermal_encoder_calls": 0,
                     "fusion_calls": 0, "language_prefill_calls": 0,
                     "first_decoder_prefill_calls": 0}

            def fused_get_image_features(pixel_values, image_grid_thw=None):
                if state["fusion_calls"]:
                    raise RuntimeError("Unexpected repeated visual prefill")
                if not torch.equal(image_grid_thw, rgb_inputs.image_grid_thw):
                    raise ValueError("RGB visual grid changed before decoder prefill")
                rgb_features = native_get(pixel_values, image_grid_thw)
                state["rgb_encoder_calls"] += 1
                state["thermal_encoder_calls"] += 1
                if len(rgb_features) != 1 or len(t_features) != 1:
                    raise ValueError("Expected one native visual sequence per image branch")
                a, b = rgb_features[0], t_features[0]
                if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                    raise ValueError("RGB/T native visual feature layout mismatch")
                fused = a + b
                if not torch.isfinite(fused).all():
                    raise ValueError("Non-finite fused visual features")
                state.update(fusion_calls=1, raw_sum_exact=torch.equal(fused, a + b),
                    feature_shape=list(fused.shape), feature_dtype=str(fused.dtype),
                    image_grid_thw=image_grid_thw.tolist())
                return (fused,)

            image_mask = rgb_inputs.input_ids == self.model.config.image_token_id
            if int(image_mask.sum()) == 0:
                raise ValueError("No native image placeholder in VLM-R1 REC input")
            rope, _ = core.get_rope_index(rgb_inputs.input_ids, rgb_inputs.image_grid_thw,
                None, attention_mask=rgb_inputs.attention_mask)
            text_positions = (rgb_inputs.attention_mask.long().cumsum(-1) - 1).masked_fill(
                rgb_inputs.attention_mask == 0, 1)
            expected_positions = torch.cat([text_positions[None], rope], dim=0)

            language = core.language_model

            def check_language(module, args, kwargs):
                hidden = kwargs.get("inputs_embeds")
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    return
                if state.get("fusion_calls") != 1:
                    raise RuntimeError("Language prefill happened before RGB-T fusion")
                expected = self.model.get_input_embeddings()(rgb_inputs.input_ids).clone()
                visual = state["fused_features"].to(expected.dtype)
                expected[image_mask] = visual
                if not torch.equal(hidden, expected):
                    raise ValueError("Actual language visual/text inputs differ from the native fused sequence")
                if not torch.equal(kwargs.get("position_ids"), expected_positions):
                    raise ValueError("Native VLM-R1 multimodal position IDs changed")
                if not torch.equal(kwargs.get("attention_mask"), rgb_inputs.attention_mask):
                    raise ValueError("Native VLM-R1 attention mask changed")
                past = kwargs.get("past_key_values")
                if past is not None and int(past.get_seq_length()) != 0:
                    raise ValueError("Expected the original empty KV cache at prefill")
                state["language_prefill_calls"] += 1
                state.update(actual_language_inputs_exact=True,
                    native_positions_exact=True, native_attention_mask_exact=True,
                    nonimage_slots_native=True, prefill_tokens=int(rgb_inputs.input_ids.shape[1]))
                state["expected_embedding"] = expected

            def check_first_decoder(module, args, kwargs):
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    return
                if not torch.equal(hidden, state.get("expected_embedding")):
                    raise ValueError("First decoder block did not receive the fused native embeddings")
                state["first_decoder_prefill_calls"] += 1
                state["actual_first_decoder_inputs_exact"] = True

            def fused_get_and_capture(pixel_values, image_grid_thw=None):
                result = fused_get_image_features(pixel_values, image_grid_thw)
                state["fused_features"] = result[0]
                return result

            core.get_image_features = fused_get_and_capture
            handles.append(language.register_forward_pre_hook(check_language, with_kwargs=True))
            handles.append(language.layers[0].register_forward_pre_hook(check_first_decoder, with_kwargs=True))
            output = self.model.generate(**rgb_inputs, use_cache=True, do_sample=False, max_new_tokens=256)
            generated = output[:, rgb_inputs.input_ids.shape[1]:]
            response = self.processor.batch_decode(generated, skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]
            if any(state[key] != 1 for key in ("rgb_encoder_calls", "thermal_encoder_calls",
                    "fusion_calls", "language_prefill_calls", "first_decoder_prefill_calls")):
                raise RuntimeError(f"Unexpected native fusion or decoder calls: {state}")

            answer = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
            match = re.search(r"\{.*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)]\s*.*\}",
                answer.group(1), re.DOTALL) if answer else None
            coords = list(map(int, match.groups())) if match else None
            grid = rgb_inputs.image_grid_thw[0]
            input_height = int(grid[1]) * int(self.processor.image_processor.patch_size)
            input_width = int(grid[2]) * int(self.processor.image_processor.patch_size)
            pred, parse_error = decode_boxes(response, rgb.width, rgb.height,
                                             expression, input_width, input_height)
            self.last_fusion_audit = {key: value for key, value in state.items()
                if key not in ("fused_features", "expected_embedding")}
            return dict(prompt=prompt, response=response, raw_coordinate_fields=coords,
                pred_xyxy=pred, parse_error=parse_error, input_width=input_width,
                input_height=input_height, input_tokens=int(rgb_inputs.input_ids.shape[1]),
                output_tokens=int(generated.shape[1]), fusion="A+B",
                fusion_audit=self.last_fusion_audit, chat_prompt=chat)
        finally:
            for handle in handles:
                handle.remove()
            if had_override:
                core.get_image_features = previous_override
            else:
                core.__dict__.pop("get_image_features", None)
            self.lock.release()
