"""WeVisOne official REC path with frozen RGB/T Qwen3-VL feature summation."""
import copy
import importlib.util
import time
from pathlib import Path
from types import MethodType

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/WeVisOneVL_zenith"


def official_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, SOURCE / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARSER = official_module("wevisone_rgbt_official_parser", "evaluation/utils/parser.py")
PROMPTS = official_module("wevisone_rgbt_official_prompts", "evaluation/utils/prompt_builder.py")
PROMPT = PROMPTS.TMPL_REFERRING_SINGLE


def parse_boxes(text, width, height):
    parsed = PARSER.parse_prediction(text, width, height, pointing=False)
    boxes = [box for values in parsed.values() for box in values if len(box) == 4]
    return dict(pred_xyxy=boxes[0] if boxes else None, candidate_boxes=boxes,
                official_parsed_prediction=parsed,
                parse_error=None if boxes else "no_box_from_official_parser")


def _sum_sequence(first, second, field):
    if first is None or second is None:
        if first is not second:
            raise RuntimeError(f"RGB/T {field} presence differs")
        return first
    if len(first) != len(second):
        raise RuntimeError(f"RGB/T {field} lengths differ: {len(first)} vs {len(second)}")
    result = []
    for index, (a, b) in enumerate(zip(first, second)):
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            raise RuntimeError(f"RGB/T {field}[{index}] tensor metadata differs")
        result.append(a + b)
    return tuple(result) if isinstance(first, tuple) else result


class Runtime:
    def __init__(self, checkpoint, device, root=None):
        import sys
        from safetensors import safe_open
        sys.path.insert(0, str(SOURCE))
        from wevisone_vl import WeVisOneVL
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        print("Loading official WeVisOne-VL-4B Transformers engine (BF16, SDPA)", flush=True)
        self.engine = WeVisOneVL(str(checkpoint), backend="transformers",
                                 device=str(self.device), dtype="bfloat16")
        self.engine.model.requires_grad_(False)
        expected = self.engine.model.state_dict()
        with safe_open(str(Path(checkpoint) / "model.safetensors"), framework="pt") as tensors:
            actual_keys = set(tensors.keys())
            missing = sorted(set(expected) - actual_keys)
            unexpected = sorted(actual_keys - set(expected))
            mismatched = [key for key in actual_keys & set(expected)
                          if list(expected[key].shape) != tensors.get_slice(key).get_shape()]
        if missing or unexpected or mismatched:
            raise RuntimeError(f"WeVisOne weight keys/shapes differ: {missing}, {unexpected}, {mismatched}")

        self.pending_thermal_inputs = None
        self.pair_metadata = {}
        original_inputs = self.engine._inputs

        def build_pair_inputs(_engine, messages, image, generation):
            rgb_inputs = original_inputs(messages, image, generation)
            if self.pending_thermal_image is None:
                raise RuntimeError("Thermal image was not set for the paired RGB-T request")
            thermal_messages = self.engine._messages(self.pending_thermal_image, self.pending_prompt)
            thermal_inputs = original_inputs(thermal_messages, self.pending_thermal_image, generation)
            if not torch.equal(rgb_inputs.input_ids, thermal_inputs.input_ids):
                raise RuntimeError("RGB/T official processor produced different text token sequences")
            if not torch.equal(rgb_inputs.image_grid_thw, thermal_inputs.image_grid_thw):
                raise RuntimeError("RGB/T official processor produced different visual grids")
            for key in ("pixel_values", "image_grid_thw"):
                if rgb_inputs[key].shape != thermal_inputs[key].shape:
                    raise RuntimeError(f"RGB/T processor tensor shape differs for {key}")
            self.pending_thermal_inputs = thermal_inputs
            self.pair_metadata = dict(
                rgb_image_grid_thw=rgb_inputs.image_grid_thw.tolist(),
                thermal_image_grid_thw=thermal_inputs.image_grid_thw.tolist(),
                rgb_pixel_shape=list(rgb_inputs.pixel_values.shape),
                thermal_pixel_shape=list(thermal_inputs.pixel_values.shape),
                input_token_count=int(rgb_inputs.input_ids.shape[1]),
                visual_fusion="elementwise sum of native Qwen3-VL image embeddings and each deepstack feature before language decoding",
            )
            return rgb_inputs

        self.engine._inputs = MethodType(build_pair_inputs, self.engine)
        qwen_model = getattr(self.engine.model, "model", None)
        if qwen_model is None or not hasattr(qwen_model, "get_image_features"):
            raise RuntimeError("Cannot locate native Qwen3-VL get_image_features fusion point")
        original_get_image_features = qwen_model.get_image_features

        def fused_get_image_features(_model, pixel_values, image_grid_thw=None, **kwargs):
            rgb_output = original_get_image_features(pixel_values, image_grid_thw, **kwargs)
            if self.pending_thermal_inputs is None:
                raise RuntimeError("No paired thermal processor output available at visual fusion")
            thermal = self.pending_thermal_inputs
            thermal_output = original_get_image_features(
                thermal.pixel_values, thermal.image_grid_thw, **kwargs)
            fused = copy.copy(rgb_output)
            fused.pooler_output = _sum_sequence(
                rgb_output.pooler_output, thermal_output.pooler_output, "image embeddings")
            fused.deepstack_features = _sum_sequence(
                rgb_output.deepstack_features, thermal_output.deepstack_features, "deepstack features")
            self.pair_metadata["fused_embedding_shapes"] = [list(x.shape) for x in fused.pooler_output]
            self.pair_metadata["fused_deepstack_shapes"] = [list(x.shape) for x in (fused.deepstack_features or [])]
            return fused

        qwen_model.get_image_features = MethodType(fused_get_image_features, qwen_model)
        self.loading = dict(model_class=type(self.engine.model).__name__, missing_keys=missing,
            unexpected_keys=unexpected, mismatched_keys=mismatched, checked_weight_tensors=len(actual_keys),
            mask_decoder_strict_loading=True, parameter_count=sum(p.numel() for p in self.engine.model.parameters()),
            pixel_decoder_parameters=sum(p.numel() for p in self.engine.mask_decoder.parameters()),
            dtype=str(self.engine.model.dtype), attention=self.engine.model.config._attn_implementation,
            backend="official Transformers", min_pixels=self.engine.min_pixels,
            max_pixels=self.engine.max_pixels, quantization=False, cpu_offload=False,
            fusion="frozen native Qwen3-VL visual embeddings: RGB + thermal; no added parameters")

    def __call__(self, rgb_path, thermal_path, expression):
        with Image.open(rgb_path) as image_file:
            rgb_image = image_file.convert("RGB")
        with Image.open(thermal_path) as image_file:
            thermal_image = image_file.convert("RGB")
        if rgb_image.size != thermal_image.size:
            raise ValueError(f"RGB/T original dimensions differ: {rgb_image.size} vs {thermal_image.size}")
        width, height = rgb_image.size
        prompt = PROMPTS.build_prompt("RefCOCOg_test", [expression], pointing=False)
        self.pending_thermal_image = thermal_image
        self.pending_prompt = prompt
        self.pending_thermal_inputs = None
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                result = self.engine.predict(rgb_image, task="referring", query=expression,
                    prompt=prompt, decode_matting=False, max_new_tokens=4096,
                    temperature=0.0, repetition_penalty=1.05)
        finally:
            torch.cuda.synchronize(self.device)
            self.pending_thermal_inputs = None
            self.pending_thermal_image = None
            self.pending_prompt = None
        elapsed = time.perf_counter() - start
        return dict(**parse_boxes(result.response, width, height), response=result.response,
            query=prompt, original_size=[width, height], **self.pair_metadata,
            inference_seconds=elapsed, process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
