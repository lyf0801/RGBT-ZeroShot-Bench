"""Frozen TreeVGR RGB-T feature addition before native Qwen2.5-VL language prefill."""
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from treevgr_rec_policy import GENERATION, PROCESSOR, SYSTEM_PROMPT, task_prompt, parse_first_final_box


class Runtime:
    def __init__(self, checkpoint, device):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), **PROCESSOR, local_files_only=True)
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", low_cpu_mem_usage=True,
            device_map={"": str(self.device)}, local_files_only=True,
            output_loading_info=True)
        bad = {key: info.get(key) for key in
               ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
               if info.get(key)}
        if bad:
            raise RuntimeError("TreeVGR strict checkpoint loading failed: " + str(bad))
        self.model = model.eval().requires_grad_(False)
        if any(parameter.is_meta for parameter in self.model.parameters()):
            raise RuntimeError("TreeVGR has unresolved meta parameters")
        self.loading = dict(
            loading_info={key: sorted(value) if isinstance(value, set) else value
                          for key, value in info.items()},
            image_processor=self.processor.image_processor.to_dict(),
            generation_config=model.generation_config.to_dict(),
            model_dtype=str(model.dtype),
            attention_implementation=model.config._attn_implementation,
            device_map={key: str(value) for key, value in
                        getattr(model, "hf_device_map", {}).items()})

    def _inputs(self, image, expression):
        from qwen_vl_utils import process_vision_info

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": task_prompt(expression)}]},
        ]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True) + "<think>"
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=images, videos=videos,
                                padding=True, return_tensors="pt").to(self.device)
        return inputs, prompt

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_pixels, expression, seed):
        with Image.open(rgb_path) as source:
            rgb = source.convert("RGB")
        width, height = rgb.size
        if thermal_pixels.dtype != np.uint8 or thermal_pixels.shape != (height, width, 3):
            raise ValueError("Thermal input must be stored uint8, repeated to RGB, and match RGB geometry")
        if not (np.array_equal(thermal_pixels[..., 0], thermal_pixels[..., 1]) and
                np.array_equal(thermal_pixels[..., 0], thermal_pixels[..., 2])):
            raise ValueError("Thermal channels are not identical copies")
        thermal = Image.fromarray(thermal_pixels, mode="RGB")
        rgb_inputs, rendered_prompt = self._inputs(rgb, expression)
        thermal_inputs, thermal_prompt = self._inputs(thermal, expression)
        if rendered_prompt != thermal_prompt or set(rgb_inputs) != set(thermal_inputs):
            raise ValueError("RGB and thermal native processor outputs differ in prompt/fields")
        for key in set(rgb_inputs) - {"pixel_values"}:
            if not torch.equal(rgb_inputs[key], thermal_inputs[key]):
                raise ValueError("RGB/T token or image-grid mismatch: " + key)
        if (rgb_inputs.pixel_values.shape != thermal_inputs.pixel_values.shape or
                rgb_inputs.image_grid_thw.shape != thermal_inputs.image_grid_thw.shape):
            raise ValueError("RGB/T native visual tensor shapes differ")

        core = self.model.model
        native_features = core.get_image_features
        had_override = "get_image_features" in core.__dict__
        previous_override = core.__dict__.get("get_image_features")
        language = core.language_model
        handles = []
        audit = dict(rgb_encoder_calls=0, thermal_encoder_calls=0, fusion_calls=0,
                     language_prefill_calls=0, decoder_prefill_calls=0)
        state = {}
        image_token_id = self.model.config.image_token_id
        image_mask = rgb_inputs.input_ids == image_token_id
        vision_position_ids, _ = core.get_rope_index(
            rgb_inputs.input_ids, rgb_inputs.image_grid_thw, None,
            attention_mask=rgb_inputs.attention_mask)
        text_position_ids = rgb_inputs.attention_mask.long().cumsum(-1) - 1
        text_position_ids = text_position_ids.masked_fill(rgb_inputs.attention_mask == 0, 1)
        position_ids = torch.cat([text_position_ids.unsqueeze(0), vision_position_ids], dim=0)

        def fused_features(pixel_values, image_grid_thw=None):
            if audit["fusion_calls"] or not torch.equal(pixel_values, rgb_inputs.pixel_values):
                raise RuntimeError("Unexpected/repeated TreeVGR visual prefill")
            if image_grid_thw is None or not torch.equal(image_grid_thw, rgb_inputs.image_grid_thw):
                raise RuntimeError("Unexpected TreeVGR native image grid")
            rgb_features = native_features(pixel_values, image_grid_thw)
            thermal_features = native_features(thermal_inputs.pixel_values,
                                               thermal_inputs.image_grid_thw)
            if len(rgb_features) != 1 or len(thermal_features) != 1:
                raise RuntimeError("TreeVGR single-image REC must produce one feature sequence per modality")
            a, b = rgb_features[0], thermal_features[0]
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                raise ValueError("TreeVGR RGB/T native projected feature tensors do not align")
            fused = a + b
            if not torch.equal(fused, a + b):
                raise RuntimeError("TreeVGR raw RGB+T feature sum verification failed")
            state.update(rgb_features=a, thermal_features=b, fused_features=fused)
            audit.update(rgb_encoder_calls=1, thermal_encoder_calls=1, fusion_calls=1,
                         raw_sum_exact=True, feature_shape=list(fused.shape),
                         feature_dtype=str(fused.dtype), image_grid_thw=image_grid_thw.tolist(),
                         visual_depth=len(core.visual.blocks),
                         spatial_merge_size=core.visual.spatial_merge_size)
            return (fused,)

        def language_prefill(_module, _args, kwargs):
            embeds = kwargs.get("inputs_embeds")
            if embeds is None or embeds.shape[1] != rgb_inputs.input_ids.shape[1]:
                return
            if "fused_features" not in state:
                raise RuntimeError("TreeVGR language prefill occurred before RGB/T visual fusion")
            expected = self.model.get_input_embeddings()(rgb_inputs.input_ids).clone()
            if int(image_mask.sum()) != state["fused_features"].shape[0]:
                raise ValueError("TreeVGR image placeholder and fused token counts differ")
            expected[image_mask] = state["fused_features"].to(expected.dtype)
            if not torch.equal(embeds, expected):
                raise RuntimeError("Actual TreeVGR language prefill differs from fused image + native text embeddings")
            actual_positions = kwargs.get("position_ids")
            if not torch.equal(actual_positions, position_ids):
                raise RuntimeError(
                    "TreeVGR native mRoPE positions differ from direct helper recomputation: "
                    f"actual_shape={None if actual_positions is None else list(actual_positions.shape)}, "
                    f"expected_shape={list(position_ids.shape)}, "
                    f"actual_head={None if actual_positions is None else actual_positions.reshape(-1)[:16].tolist()}, "
                    f"expected_head={position_ids.reshape(-1)[:16].tolist()}")
            state["expected_embeds"] = expected
            audit.update(language_prefill_calls=audit["language_prefill_calls"] + 1,
                         actual_language_inputs_exact=True, native_text_slots_retained=True,
                         native_mrope_positions_exact=True,
                         prefill_tokens=int(embeds.shape[1]))

        def first_decoder(_module, args, kwargs):
            hidden = args[0] if args else kwargs.get("hidden_states")
            if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                return
            if not torch.equal(hidden, state.get("expected_embeds")):
                raise RuntimeError("TreeVGR first decoder layer did not receive the verified fused prefill")
            audit.update(decoder_prefill_calls=audit["decoder_prefill_calls"] + 1,
                         actual_first_decoder_inputs_exact=True)

        core.get_image_features = fused_features
        handles.append(language.register_forward_pre_hook(language_prefill, with_kwargs=True))
        handles.append(language.layers[0].register_forward_pre_hook(first_decoder, with_kwargs=True))
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            output = self.model.generate(**rgb_inputs, **GENERATION)
            torch.cuda.synchronize(self.device)
            generation_seconds = time.perf_counter() - started
            ids = output[:, rgb_inputs.input_ids.shape[1]:]
            response = self.processor.batch_decode(
                ids, skip_special_tokens=False,
                clean_up_tokenization_spaces=False)[0]
            patch = self.processor.image_processor.patch_size
            grid = rgb_inputs.image_grid_thw[0]
            processed_width, processed_height = int(grid[2]) * patch, int(grid[1]) * patch
            parsed = parse_first_final_box(response, width, height,
                                           processed_width, processed_height)
            if any(audit[key] != 1 for key in ("rgb_encoder_calls", "thermal_encoder_calls",
                                               "fusion_calls", "language_prefill_calls",
                                               "decoder_prefill_calls")):
                raise RuntimeError("Unexpected TreeVGR fusion/decoder call counts: " + str(audit))
            if not all(audit.get(key) for key in ("raw_sum_exact", "actual_language_inputs_exact",
                                                  "native_text_slots_retained",
                                                  "native_mrope_positions_exact",
                                                  "actual_first_decoder_inputs_exact")):
                raise RuntimeError("TreeVGR fused-consumer assertions did not all pass: " + str(audit))
            return dict(**parsed, query=task_prompt(expression),
                        rendered_chat_prompt=rendered_prompt, response=response,
                        original_size=[width, height],
                        processed_size=[processed_width, processed_height],
                        image_grid_thw=rgb_inputs.image_grid_thw.tolist(),
                        output_tokens=int(ids.shape[1]), generation_seconds=generation_seconds,
                        fusion_audit=audit)
        finally:
            for handle in handles:
                handle.remove()
            if had_override:
                core.get_image_features = previous_override
            else:
                core.__dict__.pop("get_image_features", None)
