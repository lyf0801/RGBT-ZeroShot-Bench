"""Frozen Ferret REC: two native image encodings, raw projected token sum.

Only this predictor instance's encode_images boundary is temporarily adapted.
Region prompts are intentionally unsupported: the existing REC uses no masks.
This is a project RGB-T adapter, not Ferret's author-native RGB-T protocol.
"""
from contextlib import contextmanager
import threading

import numpy as np
from PIL import Image
import torch

from ferret_runtime import FerretRuntime


def validate_pair(rgb_image, thermal):
    if not isinstance(rgb_image, Image.Image) or rgb_image.mode != 'RGB':
        raise TypeError('RGB must be the original image converted to PIL RGB')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('T must contain the original uint8 pixels')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or min(thermal.shape[:2]) <= 0:
        raise ValueError('T must be nonempty HWC three-channel pixels')
    if rgb_image.size != (thermal.shape[1], thermal.shape[0]):
        raise ValueError('Registered RGB/T original geometry differs; no silent warp')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1])
            and np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('T must repeat its original stored first channel exactly')


def raw_sum(a, b, channels):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError('Expected dense native Ferret visual tensors')
    if a.shape != b.shape or tuple(a.shape) != (1, 576, channels):
        raise ValueError('Native RGB/T spatial token geometry differs')
    if a.dtype != torch.float16 or b.dtype != a.dtype or b.device != a.device:
        raise ValueError('Both native visual branches must share FP16 dtype/device')
    result = a + b
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite raw visual sum; never silently average or clamp')
    return result


@contextmanager
def paired_features(model, thermal_pixels, state, tensors):
    original = model.encode_images
    had_override = 'encode_images' in model.__dict__
    previous = model.__dict__.get('encode_images')
    thermal_raw, thermal_projected, thermal_regions = original(thermal_pixels)
    state['thermal_encoder_calls'] += 1
    if thermal_regions is not None:
        raise ValueError('Current Ferret REC must not activate a region feature branch')

    def encode_images(rgb_pixels, region_flag=False, region_geo_sampler=False):
        if region_flag or region_geo_sampler:
            raise ValueError('Region-conditioned Ferret is outside the audited REC route')
        if state['rgb_encoder_calls']:
            raise RuntimeError('Unexpected second image prefill during cached decoding')
        if rgb_pixels.shape != thermal_pixels.shape or rgb_pixels.dtype != thermal_pixels.dtype or rgb_pixels.device != thermal_pixels.device:
            raise ValueError('Native RGB/T pixel tensor geometry/dtype/device differs')
        rgb_raw, rgb_projected, rgb_regions = original(rgb_pixels, False, False)
        if rgb_regions is not None:
            raise ValueError('Unexpected region features in single-expression REC')
        state['rgb_encoder_calls'] += 1
        # Keep all tuple members well-defined. Only the projected member enters
        # the language model on this no-region route; raw is otherwise unused.
        raw = raw_sum(rgb_raw, thermal_raw, 1024)
        projected = raw_sum(rgb_projected, thermal_projected, 5120)
        tensors['fused'] = projected
        state['fusion_calls'] += 1
        state['processed_pixel_shape'] = list(rgb_pixels.shape)
        state['feature_shape'] = list(projected.shape)
        state['feature_dtype'] = str(projected.dtype)
        state['feature_device'] = str(projected.device)
        return raw, projected, None

    model.encode_images = encode_images
    try:
        yield
    finally:
        if had_override:
            model.encode_images = previous
        else:
            delattr(model, 'encode_images')


class FerretRGBTRuntime(FerretRuntime):
    def __init__(self, model_path, device):
        super().__init__(model_path, device)
        self.model.eval().requires_grad_(False)
        self.vision = self.model.get_vision_tower()
        self.language = self.model.get_model()
        self.projector = self.language.mm_projector
        cfg = self.model.config
        if (cfg.image_aspect_ratio, cfg.mm_vision_select_layer,
                cfg.mm_vision_select_feature, cfg.hidden_size, cfg.mm_hidden_size) != (
                'square_nocrop', -2, 'patch', 5120, 1024):
            raise ValueError('Checkpoint differs from audited native Ferret-13B configuration')
        if (self.vision.config.image_size, self.vision.config.patch_size,
                self.vision.num_patches) != (336, 14, 576):
            raise ValueError('Expected native CLIP336 patch14 with576 spatial tokens')
        dtypes = {str(p.dtype) for p in self.model.parameters() if p.is_floating_point()}
        if dtypes != {'torch.float16'}:
            raise ValueError(f'Native Ferret FP16 parameter dtypes differ: {dtypes}')
        self._signature = self._parameters()
        self._call_lock = threading.Lock()
        self.last_fusion_audit = None

    def _parameters(self):
        return tuple((name, id(p), tuple(p.shape), str(p.dtype), str(p.device),
                      bool(p.requires_grad), p._version)
                     for name, p in self.model.named_parameters())

    def __call__(self, rgb_image, thermal, phrase, index):
        from ferret.constants import IMAGE_TOKEN_INDEX
        validate_pair(rgb_image, thermal)
        if not isinstance(phrase, str):
            raise TypeError('Keep the existing REC expression string')
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant Ferret RGB-T calls are unsupported')
        state = dict(rgb_encoder_calls=0, thermal_encoder_calls=0, fusion_calls=0,
                     vision_forward_calls=0, projector_forward_calls=0,
                     language_prefill_calls=0, language_forward_calls=0,
                     region_sampler_calls=0)
        tensors, handles = {}, []
        self.last_fusion_audit = None
        try:
            if self.model.training or self.vision.training or self.projector.training:
                raise RuntimeError('Frozen Ferret must remain in eval mode')
            if self._parameters() != self._signature:
                raise RuntimeError('Ferret parameter identities/versions changed')
            thermal_pixels = self.processor.preprocess(Image.fromarray(thermal),
                return_tensors='pt', do_resize=True, do_center_crop=False,
                size=[336, 336])['pixel_values'].half().to(self.device)
            if tuple(thermal_pixels.shape) != (1, 3, 336, 336):
                raise ValueError('Unexpected native Ferret processed image shape')

            def count_vision(_module, _args, _output):
                state['vision_forward_calls'] += 1
            def count_projector(_module, _args, _output):
                state['projector_forward_calls'] += 1
            def reject_regions(_module, _args):
                state['region_sampler_calls'] += 1
                raise RuntimeError('No region prompts are allowed in this REC protocol')
            def capture_ids(_module, arguments, kwargs):
                ids = kwargs.get('input_ids', arguments[0] if arguments else None)
                if kwargs.get('region_masks') is not None:
                    raise ValueError('Current Ferret REC passes no region masks')
                if ids is not None and ids.shape[1] > 1:
                    tensors['ids'] = ids
            def check_language(_module, arguments, kwargs):
                state['language_forward_calls'] += 1
                embeddings = kwargs.get('inputs_embeds')
                if embeddings is None or embeddings.shape[1] <= 1:
                    return
                state['language_prefill_calls'] += 1
                ids = tensors['ids'][0]
                offsets = (ids == IMAGE_TOKEN_INDEX).nonzero().flatten().tolist()
                if len(offsets) != 1:
                    raise ValueError('Native REC must contain exactly one image placeholder')
                offset = offsets[0]
                actual = embeddings[:, offset:offset + 576]
                if not torch.equal(actual, tensors['fused']):
                    raise RuntimeError('Language image slots do not consume the exact raw sum')
                # Text is embedded once, then participates normally in LLaMA.
                text_ids = torch.cat((ids[:offset], ids[offset + 1:]))
                actual_text = torch.cat((embeddings[0, :offset], embeddings[0, offset + 576:]))
                expected_text = self.language.embed_tokens(text_ids)
                if not torch.equal(actual_text, expected_text):
                    raise RuntimeError('Text embedding insertion differs from native Ferret')
                state['language_prefill_shape'] = list(embeddings.shape)
                state['actual_language_image_slots_equal_raw_sum'] = True
                state['native_text_embeddings_inserted_once'] = True

            handles.append(self.vision.register_forward_hook(count_vision))
            handles.append(self.projector.register_forward_hook(count_projector))
            handles.append(self.model.register_forward_pre_hook(capture_ids, with_kwargs=True))
            handles.append(self.language.register_forward_pre_hook(check_language, with_kwargs=True))
            if hasattr(self.language, 'region_geo_sampler'):
                handles.append(self.language.region_geo_sampler.register_forward_pre_hook(reject_regions))
            with torch.inference_mode():
                with paired_features(self.model, thermal_pixels, state, tensors):
                    # Exact inherited ferret_v1 author template + sampling .001.
                    answer, prompt = super().__call__(rgb_image, phrase, index)
            expected = dict(rgb_encoder_calls=1, thermal_encoder_calls=1,
                fusion_calls=1, vision_forward_calls=2, projector_forward_calls=2,
                language_prefill_calls=1, region_sampler_calls=0)
            if any(state[k] != value for k, value in expected.items()):
                raise RuntimeError(f'Unexpected native Ferret RGB-T call counts: {state}')
            if self._parameters() != self._signature:
                raise RuntimeError('Frozen parameter identity/shape/dtype/device/version changed')
            self.last_fusion_audit = dict(state, operator='F_RGB + F_T; no division by2',
                fusion_location='encode_images projected tuple member, after CLIP and mm_projector before any language attention',
                raw_tuple_member='also summed; unused on current no-region route except dtype',
                region_masks=None, shared_encoder_instance=True, shared_projector_instance=True,
                frozen_parameters=True, parameter_signature_unchanged=True,
                logical_images_to_language=1, raw_size_hw=[rgb_image.height, rgb_image.width],
                preprocessing='native CLIPImageProcessor_GIT square336 no crop/pad',
                text='unchanged ferret_v1 REC question with original comma removal and strip',
                generation='unchanged sample .001, beams1, max_new_tokens1024, per-index seed',
                parameter_tensor_count=len(self._signature))
            return answer, prompt
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._call_lock.release()


Runtime = FerretRGBTRuntime
