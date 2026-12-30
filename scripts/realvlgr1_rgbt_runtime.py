"""RealVLG-R1 native Qwen2.5-VL RGB-T frozen-visual addition runtime."""
import hashlib
import json
import math
import re
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints/realvlgr1-gspo-bbox-3b"
REVISION = "b1a3bf631285d3bf5bdaef90d8de07f1bb2bacc0"
PROMPT = (
    'Predict the bounding box of the referred object in the image '
    'based on the instruction: "{expression}". '
    "First output the thinking process in <think></think> tags and then "
    "output the final answer in <answer></answer> tags. "
    "Follow the format: <think>thinking</think>\n"
    "<answer>(x_min,y_min),(x_max,y_max)</answer>"
)


def parse_official_box(text):
    answer = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    content = answer.group(1).strip() if answer else text.strip()
    content = re.sub(r"\s+", " ", content)
    pattern = re.compile(
        r"\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)"
        r"\s*\)?\s*[,，]\s*\(?\s*(-?\d+(?:\.\d+)?)"
        r"\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?"
    )
    match = pattern.search(content)
    if not match:
        return None, "no_official_answer_box"
    coords = [float(value) for value in match.groups()]
    if not all(math.isfinite(value) for value in coords):
        return None, "nonfinite_coordinates"
    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        return None, "degenerate_box"
    return coords, None


def raw_sum(rgb_features, thermal_features):
    if (rgb_features.shape != thermal_features.shape
            or rgb_features.dtype != thermal_features.dtype
            or rgb_features.device != thermal_features.device):
        raise ValueError("RGB and thermal native feature layouts differ")
    if (not torch.isfinite(rgb_features).all()
            or not torch.isfinite(thermal_features).all()):
        raise ValueError("Nonfinite native visual feature")
    fused = rgb_features + thermal_features
    if not torch.isfinite(fused).all():
        raise ValueError("Nonfinite raw RGB-T feature sum")
    return fused


class Runtime:
    def __init__(self, device):
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        integrity = json.loads((CHECKPOINT / "integrity_verified.json").read_text())
        if integrity.get("repo") != "cslinfeili/RealVLG-R1_GSPO_Bbox_3B" or integrity.get("revision") != REVISION:
            raise ValueError("Unpinned RealVLG checkpoint")
        self.integrity = integrity
        self.processor = AutoProcessor.from_pretrained(
            str(CHECKPOINT), local_files_only=True, padding_side="left")
        self.model, self.loading = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(CHECKPOINT), torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", device_map={"": str(self.device)},
            local_files_only=True, output_loading_info=True)
        if any(self.loading.get(key) for key in (
                "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Strict RealVLG checkpoint restoration failed: " + str(self.loading))
        self.model.eval().requires_grad_(False)
        if any(parameter.is_meta for parameter in self.model.parameters()):
            raise ValueError("Unresolved RealVLG parameter")
        core = self.model.model
        if (len(core.visual.blocks) != 32 or core.visual.config.patch_size != 14
                or core.visual.fullatt_block_indexes != [7, 15, 23, 31]
                or core.visual.spatial_merge_size != 2):
            raise ValueError("RealVLG native Qwen2.5-VL vision architecture differs")
        if (self.model.config._attn_implementation != "flash_attention_2"
                or core.visual.config._attn_implementation != "flash_attention_2"
                or core.language_model.config._attn_implementation != "flash_attention_2"):
            raise ValueError("Official RealVLG FlashAttention2 path is required")
        self.lock = threading.Lock()
        self.last_fusion_audit = {}
        self.capture = False
        self.captured = None

    def inputs(self, image, expression):
        task = PROMPT.format(expression=expression)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": task}]}]
        chat = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[chat], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.device)
        if "pixel_values_videos" in inputs:
            raise ValueError("RealVLG RGB-T evaluator accepts still images only")
        return inputs, task, chat

    def generate(self, inputs):
        generated = self.model.generate(
            **inputs, max_new_tokens=512, do_sample=False, use_cache=True,
            pad_token_id=self.processor.tokenizer.eos_token_id)
        token_ids = generated[:, inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        pred, parse_error = parse_official_box(response)
        # Preserve original author and current RGB/T parser even at the token cap.
        return dict(response=response, response_token_ids=token_ids[0].cpu().tolist(),
                    output_tokens=int(token_ids.shape[1]), truncated=token_ids.shape[1] >= 512,
                    pred_xyxy=pred, parse_error=parse_error)

    @torch.inference_mode()
    def native(self, image, expression):
        inputs, task, chat = self.inputs(image, expression)
        return dict(**self.generate(inputs), task_prompt=task, actual_chat_prompt=chat,
                    image_grid_thw=inputs.image_grid_thw.tolist())

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal, expression):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent RealVLG request on one model replica")
        core = self.model.model
        language = core.language_model
        original_get_features = core.get_image_features
        had_instance_override = "get_image_features" in core.__dict__
        old_instance_override = core.__dict__.get("get_image_features")
        handles = []
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):
                raise ValueError("Frozen eval-mode RealVLG model required")
            with Image.open(rgb_path) as source:
                rgb = source.convert("RGB")
            width, height = rgb.size
            if (thermal.dtype != np.uint8 or thermal.shape != (height, width, 3)
                    or not (np.array_equal(thermal[..., 0], thermal[..., 1])
                            and np.array_equal(thermal[..., 0], thermal[..., 2]))):
                raise ValueError("Expected paired uint8 thermal channel repeated to RGB geometry")
            rgb_inputs, task, chat = self.inputs(rgb, expression)
            thermal_inputs, thermal_task, thermal_chat = self.inputs(Image.fromarray(thermal), expression)
            if task != thermal_task or chat != thermal_chat or set(rgb_inputs) != set(thermal_inputs):
                raise ValueError("Paired native prompts or processor fields differ")
            for key in set(rgb_inputs) - {"pixel_values"}:
                if not torch.equal(rgb_inputs[key], thermal_inputs[key]):
                    raise ValueError("Paired token/grid/position inputs differ: " + key)

            grid = rgb_inputs.image_grid_thw
            positions, _ = core.get_rope_index(
                rgb_inputs.input_ids, grid, None, attention_mask=rgb_inputs.attention_mask)
            text_positions = (rgb_inputs.attention_mask.long().cumsum(-1) - 1).masked_fill(
                rgb_inputs.attention_mask == 0, 1)
            expected_positions = torch.cat([text_positions[None], positions], dim=0)
            state = {}
            audit = {key: 0 for key in (
                "rgb_encoder_calls", "thermal_encoder_calls", "fusion_calls",
                "language_prefill_calls", "first_decoder_prefill_calls")}

            def get_fused_features(pixel_values, image_grid_thw=None):
                if audit["fusion_calls"] or not torch.equal(pixel_values, rgb_inputs.pixel_values):
                    raise ValueError("Unexpected or repeated visual prefill")
                if not torch.equal(image_grid_thw, rgb_inputs.image_grid_thw):
                    raise ValueError("Visual grid differs from the native processor grid")
                rgb_features = original_get_features(rgb_inputs.pixel_values, rgb_inputs.image_grid_thw)
                thermal_features = original_get_features(thermal_inputs.pixel_values, thermal_inputs.image_grid_thw)
                if len(rgb_features) != 1 or len(thermal_features) != 1:
                    raise ValueError("Exactly one RGB and one thermal feature sequence required")
                fused = raw_sum(rgb_features[0], thermal_features[0])
                state["fused"] = fused
                if self.capture:
                    state.update(rgb_features=rgb_features[0].clone(),
                                 thermal_features=thermal_features[0].clone())
                audit.update(rgb_encoder_calls=1, thermal_encoder_calls=1, fusion_calls=1,
                             raw_sum_exact=torch.equal(fused, rgb_features[0] + thermal_features[0]),
                             feature_shape=list(fused.shape), feature_dtype=str(fused.dtype),
                             image_grid_thw=grid.tolist(), vision_blocks=32,
                             full_attention_blocks=list(core.visual.fullatt_block_indexes))
                return (fused,)

            def check_language_prefill(module, args, kwargs):
                hidden = kwargs.get("inputs_embeds")
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    return
                image_mask = rgb_inputs.input_ids == self.model.config.image_token_id
                expected = self.model.get_input_embeddings()(rgb_inputs.input_ids).clone()
                expected[image_mask] = state["fused"].to(expected.dtype)
                if (not torch.equal(hidden, expected)
                        or not torch.equal(kwargs["position_ids"], expected_positions)
                        or not torch.equal(kwargs["attention_mask"], rgb_inputs.attention_mask)):
                    raise ValueError("Fused image features or original text/mRoPE/mask changed")
                cache = kwargs.get("past_key_values")
                if not kwargs.get("use_cache") or cache is None or int(cache.get_seq_length()) != 0:
                    raise ValueError("Expected original empty cache at native language prefill")
                audit.update(language_prefill_calls=audit["language_prefill_calls"] + 1,
                             actual_language_inputs_exact=True, native_mrope_positions_exact=True,
                             native_attention_mask_exact=True, prefill_tokens=int(hidden.shape[1]),
                             cache_initial_length=0)
                state["expected_hidden"] = expected
                if self.capture:
                    state.update(language_input=hidden.clone(),
                                 language_position_ids=kwargs["position_ids"].clone(),
                                 language_attention_mask=kwargs["attention_mask"].clone())

            def check_decoder_prefill(module, args, kwargs):
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    return
                cache = kwargs.get("past_key_values")
                if (not torch.equal(hidden, state["expected_hidden"]) or not kwargs.get("use_cache")
                        or cache is None or int(cache.get_seq_length()) != 0):
                    raise ValueError("First native decoder input/cache differs from fused prefill")
                audit.update(first_decoder_prefill_calls=audit["first_decoder_prefill_calls"] + 1,
                             actual_first_decoder_inputs_exact=True)
                if self.capture:
                    state.update(decoder_input=hidden.clone(),
                                 decoder_position_ids=kwargs["position_ids"].clone(),
                                 decoder_rope=tuple(value.clone() for value in kwargs["position_embeddings"]))

            core.get_image_features = get_fused_features
            handles.append(language.register_forward_pre_hook(check_language_prefill, with_kwargs=True))
            handles.append(language.layers[0].register_forward_pre_hook(check_decoder_prefill, with_kwargs=True))
            result = self.generate(rgb_inputs)
            required = ("rgb_encoder_calls", "thermal_encoder_calls", "fusion_calls",
                        "language_prefill_calls", "first_decoder_prefill_calls")
            if any(audit[key] != 1 for key in required):
                raise ValueError("Unexpected RealVLG native fusion/prefill count: " + str(audit))
            self.last_fusion_audit = audit
            if self.capture:
                state.update(rgb_inputs=rgb_inputs, thermal_inputs=thermal_inputs)
                self.captured = state
            grid_list = grid.tolist()
            return dict(
                **result, width=width, height=height,
                input_phrase=expression, task_prompt=task, prompt=task,
                actual_chat_prompt=chat,
                input_geometry=dict(original_size=[width, height], image_grid_thw=grid_list,
                                    pixel_values_shape=list(rgb_inputs.pixel_values.shape),
                                    input_tokens=int(rgb_inputs.input_ids.shape[1])),
                image_grid_thw=grid_list, input_tokens=int(rgb_inputs.input_ids.shape[1]),
                fusion_audit=audit, fusion="A+B",
                rgb_pixels_sha256=hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest(),
                thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest())
        finally:
            for handle in handles:
                handle.remove()
            if had_instance_override:
                core.get_image_features = old_instance_override
            else:
                core.__dict__.pop("get_image_features", None)
            self.lock.release()
