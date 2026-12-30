"""Feature-sum adapter at VPP-LLaVA's native CLIP and DETR branches."""
from __future__ import annotations

from types import MethodType

import torch
import torch.nn.functional as F


def _sum_features(rgb, thermal, label):
    if rgb.shape != thermal.shape:
        raise ValueError(f'{label} shape mismatch: {tuple(rgb.shape)} vs {tuple(thermal.shape)}')
    if rgb.dtype != thermal.dtype or rgb.device != thermal.device:
        raise ValueError(f'{label} dtype/device mismatch')
    return rgb + thermal


class FusionAdapter:
    def __init__(self, model):
        self.model = model
        self.thermal_pixels = None
        self.thermal_extra = None
        self.thermal_mask = None
        self.calls = {'clip_rgb': 0, 'clip_thermal': 0, 'detr_rgb': 0,
                      'detr_thermal': 0, 'clip_sum': 0, 'detr_sum': 0}
        model.encode_images = MethodType(self._encode_images, model)
        model.encode_extra_images = MethodType(self._encode_extra_images, model)

    def set_thermal(self, pixels, extra, mask):
        self.thermal_pixels = pixels
        self.thermal_extra = extra
        self.thermal_mask = mask
        self.calls = {key: 0 for key in self.calls}

    def _require_pair(self, rgb, thermal, label):
        if thermal is None:
            raise RuntimeError(f'{label}: thermal input was not set')
        if rgb.shape != thermal.shape:
            raise ValueError(f'{label} input shape mismatch: {tuple(rgb.shape)} vs {tuple(thermal.shape)}')
        if rgb.dtype != thermal.dtype or rgb.device != thermal.device:
            raise ValueError(f'{label} input dtype/device mismatch')

    def _encode_images(self, language_model, images, extra_image_features):
        if self.thermal_pixels is None:
            raise RuntimeError('RGB-T CLIP fusion requires paired thermal pixels')
        self._require_pair(images, self.thermal_pixels, 'CLIP pixels')
        core = language_model.get_model()
        batch = images.shape[0]

        visual_prompt = core.visual_prompt.to(images.device)
        visual_prompt = visual_prompt.unsqueeze(0).expand(batch, -1, -1, -1)
        visual_mask = core.visual_mask.to(images.device).unsqueeze(0).unsqueeze(0)
        alpha = core.extra_alpha
        rgb_prompt = alpha * images + (1 - alpha) * (visual_prompt * visual_mask)
        thermal_prompt = alpha * self.thermal_pixels + (1 - alpha) * (visual_prompt * visual_mask)

        rgb_features = core.get_vision_tower()(rgb_prompt)
        thermal_features = core.get_vision_tower()(thermal_prompt)
        fused_features = _sum_features(rgb_features, thermal_features, 'CLIP vision features')
        self.calls['clip_rgb'] += 1
        self.calls['clip_thermal'] += 1
        self.calls['clip_sum'] += 1

        projected = core.mm_projector(fused_features)
        if extra_image_features is not None:
            if projected.shape[0] != extra_image_features.shape[0]:
                raise ValueError('CLIP and DETR feature batch sizes differ')
            return torch.cat([projected, extra_image_features], dim=1)
        return projected

    def _raw_detr_features(self, language_model, nested):
        from llava.model.multimodal_encoder.detr_queries.misc import NestedTensor

        core = language_model.get_model()
        imgs, mask = nested.decompose()
        batch = imgs.shape[0]
        visual_prompt = core.visual_prompt.to(imgs.device)
        visual_prompt = visual_prompt.unsqueeze(0).expand(batch, -1, -1, -1)
        visual_prompt = F.interpolate(visual_prompt.view(batch, -1, 336, 336), (640, 640))
        visual_mask = core.visual_mask.to(imgs.device).unsqueeze(0).unsqueeze(0)
        visual_mask = F.interpolate(visual_mask.view(1, -1, 336, 336), (640, 640))
        prompt_images = core.extra_alpha * imgs + (1 - core.extra_alpha) * (visual_prompt * visual_mask)
        features = core.get_extra_vision_tower()(NestedTensor(prompt_images, mask))
        return features

    def _encode_extra_images(self, language_model, images):
        from llava.model.multimodal_encoder.detr_queries.misc import NestedTensor

        if self.thermal_extra is None or self.thermal_mask is None:
            raise RuntimeError('RGB-T DETR fusion requires paired thermal input')
        self._require_pair(images.tensors, self.thermal_extra, 'DETR pixels')
        if images.mask.shape != self.thermal_mask.shape or not torch.equal(images.mask, self.thermal_mask):
            raise ValueError('RGB/T DETR padding masks differ')
        thermal_nested = NestedTensor(self.thermal_extra, self.thermal_mask)
        rgb_features = self._raw_detr_features(language_model, images)
        thermal_features = self._raw_detr_features(language_model, thermal_nested)
        fused_features = _sum_features(rgb_features, thermal_features, 'DETR query features')
        self.calls['detr_rgb'] += 1
        self.calls['detr_thermal'] += 1
        self.calls['detr_sum'] += 1
        return language_model.get_model().get_grd_projector()(fused_features)

    def audit(self):
        expected = {key: 1 for key in self.calls}
        if self.calls != expected:
            raise RuntimeError(f'Unexpected VPP RGB-T branch calls: {self.calls}')
        return {
            'fusion': 'raw elementwise F_RGB + F_T; no averaging or learned layer',
            'CLIP': 'sum native 336x336 CLIP tower outputs before unchanged mm_projector',
            'DETR': 'sum complete native DETR query features before unchanged grd_projector',
            'calls': dict(self.calls),
        }
