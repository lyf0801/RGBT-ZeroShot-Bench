"""Official UFO REC-ft forward with frozen InternVL visual-token A+B fusion."""
import contextlib
import copy
import hashlib
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from ufo_runtime_zenith import CONFIG


def _restore(obj, name, had, value):
    if had:
        setattr(obj, name, value)
    else:
        delattr(obj, name)


class Runtime:
    def __init__(self, checkpoint, device, root, log_dir=None):
        from mmengine.config import Config
        from mmengine.dataset import Compose, pseudo_collate
        from transformers import AutoModel
        from mmdet.utils import register_all_modules
        from mmdet.registry import MODELS
        from ufo_integrity_zenith import DELTA

        torch.cuda.set_device(torch.device(device))
        register_all_modules()
        checkpoint, root = Path(checkpoint), Path(root)
        cfg = Config.fromfile(str(root / "vendor/UFO_zenith" / CONFIG))
        model_cfg = copy.deepcopy(cfg.model)
        model_cfg.backbone.name_or_path = str(checkpoint / "base")
        model_cfg.tokenizer.name_or_path = str(checkpoint / "base")
        model_cfg.backbone.local_files_only = True
        model_cfg.tokenizer.local_files_only = True
        model_cfg.backbone.use_flash_attn = False
        model_cfg.backbone.low_cpu_mem_usage = True
        base_loading = []
        original_load = AutoModel.from_pretrained

        def observed_load(*args, **kwargs):
            model, info = original_load(*args, **kwargs, output_loading_info=True)
            base_loading.append(info)
            return model

        log_dir = Path(log_dir or checkpoint)
        log_dir.mkdir(parents=True, exist_ok=True)
        print("Loading official InternVL2.5 base and UFO REC-ft delta", flush=True)
        with (log_dir / "native_constructor.log").open("w") as stream:
            with contextlib.redirect_stdout(stream), patch.object(AutoModel, "from_pretrained", observed_load):
                self.model = MODELS.build(model_cfg)
        if len(base_loading) != 1 or any(base_loading[0].get(k) for k in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete official base loading: {base_loading}")
        state = torch.load(checkpoint / DELTA, map_location="cpu", weights_only=False)
        if "state_dict" in state:
            state = state["state_dict"]
        required = {name for name, parameter in self.model.named_parameters() if parameter.requires_grad}
        missing = sorted(required - state.keys())
        if missing:
            raise RuntimeError(f"Official REC delta lacks trained parameters: {missing}")
        loaded = self.model.load_state_dict(state, strict=False)
        if loaded.unexpected_keys or any("lora" in key for key in loaded.missing_keys):
            raise RuntimeError(f"Unexpected REC delta loading: {loaded}")
        self.loading = dict(base_loading=base_loading[0], delta_tensor_count=len(state),
            required_delta_parameters=len(required), missing_trained_parameters=missing,
            unexpected_delta_keys=loaded.unexpected_keys, frozen_base_keys_omitted_from_delta=loaded.missing_keys,
            parameters_dtype=str(next(self.model.parameters()).dtype), autocast_dtype=str(self.model.dtype))
        del state
        self.model.eval().requires_grad_(False).to(device)
        self.pipeline = Compose(cfg.grounding_test_pipeline)
        self.collate, self.device = pseudo_collate, device
        self.capture = {}
        self.fusion_audit = {}
        self.model.backbone.vision_model.register_forward_pre_hook(self._observe_vision, with_kwargs=True)
        head = self.model.task_specific_heads["grounding_head"]
        native_predict = head._predict_single

        def observe_prediction(logits, ids, img_meta, rescale=True, tokenizer=None):
            self.capture["raw_responses"] = tokenizer.batch_decode(ids)
            self.capture["generated_token_ids"] = ids.detach().cpu().tolist()
            self.capture["generated_token_probabilities"] = logits.float().detach().cpu().tolist()
            return native_predict(logits, ids, img_meta, rescale, tokenizer)

        head._predict_single = observe_prediction

    def _observe_vision(self, module, inputs, kwargs):
        pixels = inputs[0] if inputs else kwargs["pixel_values"]
        self.capture.setdefault("vision_calls", []).append(dict(shape=list(pixels.shape), dtype=str(pixels.dtype)))

    @staticmethod
    def _split(inputs):
        from mmdet.models.detectors.internvl_utils import split_image
        values = inputs.permute(0, 2, 3, 1).cpu().numpy()
        patches, layouts = [], []
        for image in values:
            patch, layout = split_image(Image.fromarray(image.astype(np.uint8)))
            patches.append(patch)
            layouts.append(tuple(layout))
        if len(set(layouts)) != 1:
            raise RuntimeError(f"Inconsistent official tile layout in batch: {layouts}")
        return torch.cat(patches).to(inputs.device), layouts[0]

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_path, phrase):
        rgb_data = self.pipeline(dict(img_path=str(rgb_path), text=phrase))
        thermal_data = self.pipeline(dict(img_path=str(thermal_path), text=phrase))
        rgb_batch = self.model.data_preprocessor(self.collate([rgb_data]), training=False)
        thermal_batch = self.model.data_preprocessor(self.collate([thermal_data]), training=False)
        sample = rgb_batch["data_samples"][0]
        if any("gt" in key for key in sample.keys()):
            raise RuntimeError("Unexpected GT field in RGB inference input")
        if any("gt" in key for key in thermal_batch["data_samples"][0].keys()):
            raise RuntimeError("Unexpected GT field in thermal inference input")
        # Run the official model preprocessor on both branches before split_image.
        t_inputs = thermal_batch["inputs"]
        r_inputs = rgb_batch["inputs"]
        if r_inputs.shape != t_inputs.shape:
            raise RuntimeError(f"Official RGB/T pipeline tensor geometry differs: {tuple(r_inputs.shape)} vs {tuple(t_inputs.shape)}")
        thermal_patches, thermal_layout = self._split(t_inputs)
        expected_rgb_patches, rgb_layout = self._split(r_inputs)
        if rgb_layout != thermal_layout or expected_rgb_patches.shape != thermal_patches.shape:
            raise RuntimeError("Official RGB/T split_image tile layouts differ")
        self.capture = dict(cleaned_expression=sample.text,
            native_prompt=self.model.task_specific_heads["grounding_head"].get_conversations([sample], False)[0],
            pipeline_tensor_shape=list(r_inputs.shape), scale_factor=list(map(float, sample.scale_factor)),
            thermal_pipeline_tensor_shape=list(t_inputs.shape), thermal_layout=list(thermal_layout), vision_calls=[])
        backbone = self.model.backbone
        native_extract = backbone.extract_feature
        native_pre = self.model.pre_transformer
        native_forward = self.model.forward_transformer
        saved = [(backbone, "extract_feature", "extract_feature" in backbone.__dict__, backbone.__dict__.get("extract_feature")),
                 (self.model, "pre_transformer", "pre_transformer" in self.model.__dict__, self.model.__dict__.get("pre_transformer")),
                 (self.model, "forward_transformer", "forward_transformer" in self.model.__dict__, self.model.__dict__.get("forward_transformer"))]
        tensors = {}
        state = dict(extract_calls=0, pre_transformer_calls=0, transformer_calls=0)

        def fused_extract(rgb_patches):
            if state["extract_calls"]:
                raise RuntimeError("Unexpected repeated UFO visual extraction")
            if rgb_patches.shape != expected_rgb_patches.shape or not torch.equal(rgb_patches, expected_rgb_patches):
                raise RuntimeError("Official detector RGB patches differ from paired RGB preprocessing")
            rgb_features = native_extract(rgb_patches)
            thermal_features = native_extract(thermal_patches)
            if rgb_features.shape != thermal_features.shape or rgb_features.dtype != thermal_features.dtype:
                raise RuntimeError("RGB/T official projected feature layouts differ")
            fused = rgb_features + thermal_features
            if not torch.isfinite(fused).all():
                raise RuntimeError("Non-finite raw RGB+T visual features")
            tensors.update(rgb=rgb_features, thermal=thermal_features, fused=fused)
            self.capture.update(rgb_patch_shape=list(rgb_patches.shape), thermal_patch_shape=list(thermal_patches.shape),
                rgb_tile_layout=list(rgb_layout), feature_shape=list(fused.shape),
                raw_sum_exact=bool(torch.equal(fused, rgb_features + thermal_features)))
            state["extract_calls"] += 1
            return fused

        def observe_pre(patch_embed, patch_resolution, batch_data_samples=None):
            state["pre_transformer_calls"] += 1
            exact = torch.equal(patch_embed, tensors["fused"])
            self.capture["pre_transformer_received_fused_exactly"] = exact
            if state["pre_transformer_calls"] != 1 or not exact:
                raise RuntimeError("UFO pre_transformer did not receive the exact RGB+T sum")
            return native_pre(patch_embed, patch_resolution, batch_data_samples)

        def observe_transformer(patch_embed, patch_resolution, batch_data_samples):
            state["transformer_calls"] += 1
            exact = torch.equal(patch_embed, tensors["fused"])
            self.capture["native_transformer_received_fused_exactly"] = exact
            if state["transformer_calls"] != 1 or not exact:
                raise RuntimeError("UFO grounding transformer did not receive the exact RGB+T sum")
            return native_forward(patch_embed, patch_resolution, batch_data_samples)

        try:
            backbone.extract_feature = fused_extract
            self.model.pre_transformer = observe_pre
            self.model.forward_transformer = observe_transformer
            torch.cuda.synchronize(self.device)
            start = __import__("time").perf_counter()
            # Equivalent to BaseModel.test_step after its single data_preprocessor call.
            output = self.model._run_forward(rgb_batch, mode="predict")[0]
            torch.cuda.synchronize(self.device)
            elapsed = __import__("time").perf_counter() - start
        finally:
            for obj, name, had, value in saved:
                _restore(obj, name, had, value)
        if state != dict(extract_calls=1, pre_transformer_calls=1, transformer_calls=1):
            raise RuntimeError(f"Unexpected UFO RGB-T call counts: {state}")
        boxes = output.pred_bboxes.float().cpu().tolist()
        if len(boxes) != 1:
            raise RuntimeError(f"Official REC expected one box, got {len(boxes)}")
        box = boxes[0]
        valid = all(math.isfinite(value) for value in box) and box[2] > box[0] and box[3] > box[1]
        self.fusion_audit = dict(state, **self.capture)
        return dict(pred_xyxy=box if valid else None, candidate_boxes=boxes,
            raw_response=self.capture.get("raw_responses", [None])[0] if self.capture.get("raw_responses") else None,
            inference_seconds=elapsed, native_trace=self.capture,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(self.device), fusion_audit=self.fusion_audit)
