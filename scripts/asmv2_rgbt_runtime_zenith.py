"""ASMv2 RGB-T: native shared visual encoding twice, raw token sum, REC once.

Only this predictor instance's encode_images boundary is temporarily adapted.
Original ASMv2 loading, CLIP square padding, prompt, FP16 generation and box parser
are inherited unchanged. This is a project RGB-T protocol, not author-native RGB-T.
"""
from contextlib import contextmanager
import threading

import numpy as np
from PIL import Image
import torch

from asmv2_runtime import ASMv2Runtime


def validate_pair(rgb_image, thermal_repeated):
    if not isinstance(rgb_image, Image.Image) or rgb_image.mode != 'RGB':
        raise TypeError('RGB input must be the original image converted to PIL RGB')
    if not isinstance(thermal_repeated, np.ndarray) or thermal_repeated.dtype != np.uint8:
        raise TypeError('T must be a uint8 numpy array')
    if thermal_repeated.ndim != 3 or thermal_repeated.shape[2] != 3:
        raise ValueError('T must be a nonempty HWC three-channel image')
    if min(thermal_repeated.shape[:2]) <= 0:
        raise ValueError('T must be nonempty')
    if (thermal_repeated.shape[1], thermal_repeated.shape[0]) != rgb_image.size:
        raise ValueError('RGB/T original geometry differs; never silently register/resize')
    if not (np.array_equal(thermal_repeated[..., 0], thermal_repeated[..., 1])
            and np.array_equal(thermal_repeated[..., 0], thermal_repeated[..., 2])):
        raise ValueError('T must repeat its original stored first channel exactly three times')


def raw_add_projected_features(rgb, thermal):
    """Checked raw A+B, without averaging or learnable modules."""
    if not isinstance(rgb, torch.Tensor) or not isinstance(thermal, torch.Tensor):
        raise TypeError('ASMv2 encode_images must return dense visual token tensors')
    if rgb.ndim != 3 or rgb.shape != thermal.shape or rgb.shape[0] != 1:
        raise ValueError('RGB/T batch/token/channel feature dimensions differ')
    if rgb.dtype != thermal.dtype or rgb.device != thermal.device:
        raise ValueError('RGB/T projected features have different dtype/device')
    if rgb.dtype != torch.float16:
        raise ValueError(f'ASMv2 native RGB-T features must remain FP16, got {rgb.dtype}')
    return rgb + thermal


@contextmanager
def paired_projected_features(model, thermal_pixels, expected_tokens, expected_hidden, state):
    """Sum both native CLIP+MLP outputs, then insert ONE image-token sequence."""
    original = model.encode_images
    had_override = 'encode_images' in model.__dict__
    previous = model.__dict__.get('encode_images')
    thermal_features = original(thermal_pixels)
    state['thermal_encoder_calls'] += 1
    if tuple(thermal_features.shape) != (1, expected_tokens, expected_hidden):
        raise ValueError(f'Unexpected native ASMv2 visual geometry: {tuple(thermal_features.shape)}')

    def paired_encode_images(rgb_pixels):
        if state['rgb_encoder_calls']:
            raise RuntimeError('Unexpected second native image prefill during cached decoding')
        if not isinstance(rgb_pixels, torch.Tensor) or rgb_pixels.shape != thermal_pixels.shape:
            raise ValueError('Native RGB/T processed pixel dimensions differ')
        if rgb_pixels.dtype != thermal_pixels.dtype or rgb_pixels.device != thermal_pixels.device:
            raise ValueError('Native RGB/T processed pixel dtype/device differs')
        rgb_features = original(rgb_pixels)
        state['rgb_encoder_calls'] += 1
        fused = raw_add_projected_features(rgb_features, thermal_features)
        state['fusion_calls'] += 1
        state['processed_pixel_shape'] = list(rgb_pixels.shape)
        state['feature_shape'] = list(fused.shape)
        state['feature_dtype'] = str(fused.dtype)
        state['feature_device'] = str(fused.device)
        return fused

    model.encode_images = paired_encode_images
    try:
        yield
    finally:
        if had_override:
            model.encode_images = previous
        else:
            delattr(model, 'encode_images')


class ASMv2RGBTRuntime(ASMv2Runtime):
    """Same checkpoint and native REC interface with two visual branches."""
    def __init__(self, model_path, device):
        super().__init__(model_path, device)
        self.model.eval().requires_grad_(False)
        self.vision = self.model.get_vision_tower()
        self.language = self.model.get_model()
        self.projector = self.language.mm_projector
        cfg = self.model.config
        if (cfg.image_aspect_ratio != 'pad' or cfg.mm_projector_type != 'mlp2x_gelu'
                or cfg.mm_vision_select_layer != -2 or cfg.mm_vision_select_feature != 'patch'):
            raise ValueError('ASMv2 checkpoint differs from audited native visual configuration')
        self.expected_tokens = self.vision.num_patches
        self.expected_hidden = cfg.hidden_size
        if (self.vision.config.image_size, self.vision.config.patch_size,
                self.expected_tokens, self.expected_hidden) != (336, 14, 576, 5120):
            raise ValueError('Expected official ASMv2 CLIP336 patch14 / LLaMA13B geometry')
        floating = {str(p.dtype) for p in self.model.parameters() if p.is_floating_point()}
        if floating != {'torch.float16'}:
            raise ValueError(f'ASMv2 floating parameter dtypes differ from native FP16: {floating}')
        self._parameter_signature = self._parameters()
        self._call_lock = threading.Lock()
        self.last_fusion_audit = None

    def _parameters(self):
        return tuple((name, id(p), tuple(p.shape), str(p.dtype), str(p.device),
                      bool(p.requires_grad), p._version)
                     for name, p in self.model.named_parameters())

    def __call__(self, rgb_image, thermal_repeated, phrase, index):
        from llava.mm_utils import process_images
        validate_pair(rgb_image, thermal_repeated)
        if not isinstance(phrase, str):
            raise TypeError('REC expression must preserve the original string')
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant ASMv2 RGB-T calls are not supported')
        self.last_fusion_audit = None
        state = dict(rgb_encoder_calls=0, thermal_encoder_calls=0, fusion_calls=0,
                     vision_forward_calls=0, projector_forward_calls=0,
                     language_prefill_calls=0, language_forward_calls=0)
        handles = []
        try:
            if self.model.training or self.vision.training or self.projector.training:
                raise RuntimeError('ASMv2 RGB-T model must stay in eval mode')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('ASMv2 model parameters changed before paired inference')
            thermal_image = Image.fromarray(thermal_repeated, mode='RGB')
            thermal_pixels = process_images([thermal_image], self.processor, self.model.config)
            if not isinstance(thermal_pixels, torch.Tensor) or tuple(thermal_pixels.shape) != (1, 3, 336, 336):
                raise ValueError('Native ASMv2 image processing did not yield one CLIP336 image')
            thermal_pixels = thermal_pixels.to(device=self.device, dtype=torch.float16)

            def count_vision(_module, _args, _output):
                state['vision_forward_calls'] += 1
            def count_projector(_module, _args, _output):
                state['projector_forward_calls'] += 1
            def count_language(_module, arguments, kwargs):
                state['language_forward_calls'] += 1
                embeddings = kwargs.get('inputs_embeds')
                if embeddings is not None and embeddings.ndim == 3 and embeddings.shape[1] > 1:
                    state['language_prefill_calls'] += 1
                    state['language_prefill_shape'] = list(embeddings.shape)
            handles.append(self.vision.register_forward_hook(count_vision))
            handles.append(self.projector.register_forward_hook(count_projector))
            handles.append(self.language.register_forward_pre_hook(count_language, with_kwargs=True))
            with torch.inference_mode():
                with paired_projected_features(self.model, thermal_pixels,
                        self.expected_tokens, self.expected_hidden, state):
                    # Exact inherited author vicuna_v1 REC prompt and greedy128.
                    answer, prompt = super().__call__(rgb_image, phrase, index)
            expected = dict(rgb_encoder_calls=1, thermal_encoder_calls=1, fusion_calls=1,
                            vision_forward_calls=2, projector_forward_calls=2,
                            language_prefill_calls=1)
            if any(state[k] != v for k, v in expected.items()):
                raise RuntimeError(f'Unexpected ASMv2 paired encoding/decoding call counts: {state}')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('ASMv2 model parameter identity/version changed during paired inference')
            self.last_fusion_audit = dict(state,
                operator='F_RGB + F_T (no division by two)', precision='FP16 native ASMv2',
                fusion_location='native encode_images after CLIP layer -2 patch selection and existing mm_projector, before image token insertion',
                shared_encoder_instance=True, shared_projector_instance=True,
                frozen_parameters=True, no_new_learned_layers=True,
                parameter_identity_shape_dtype_device_version_unchanged=True,
                parameter_tensor_count=len(self._parameter_signature),
                raw_size_hw=[rgb_image.height, rgb_image.width],
                preprocessing='same native process_images: mean-color square pad, CLIP336',
                logical_images_to_language=1, text='unchanged author vicuna_v1 REC prompt',
                decoding='unchanged inherited greedy, beams1, max_new_tokens128, use_cacheTrue')
            return answer, prompt
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._call_lock.release()


Runtime = ASMv2RGBTRuntime
