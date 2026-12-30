"""Frozen APE FP32 RGB+T feature addition, scoped to this predictor process.

The native APE DefaultPredictor still owns checkpoint loading, image color
conversion, augmentation, text construction, model forward and postprocessing.
Only its backbone's continuous output dictionary is replaced, inside a scoped
forward hook, by the raw sum of the two calls to the SAME backbone instance.
"""
from collections.abc import Mapping
import threading

import numpy as np
import torch

EXPECTED_FEATURES = ('p2', 'p3', 'p4', 'p5', 'p6')


def validate_pair(rgb_bgr, thermal_repeated):
    """Do not silently resize/register or convert bit depth/channel contents."""
    for name, image in [('RGB', rgb_bgr), ('T', thermal_repeated)]:
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError(f'{name} must be a uint8 numpy array')
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
            raise ValueError(f'{name} must have nonempty HWC shape with three channels')
    if rgb_bgr.shape != thermal_repeated.shape:
        raise ValueError(f'RGB/T raw geometry mismatch: {rgb_bgr.shape} vs {thermal_repeated.shape}')
    if not (np.array_equal(thermal_repeated[..., 0], thermal_repeated[..., 1])
            and np.array_equal(thermal_repeated[..., 0], thermal_repeated[..., 2])):
        raise ValueError('T must repeat its original single stored channel three times')


def raw_add_features(rgb_features, thermal_features):
    """Pure, checked elementwise sum; no averaging, projection or metadata sum."""
    if not isinstance(rgb_features, Mapping) or not isinstance(thermal_features, Mapping):
        raise TypeError('Expected APE backbone feature dictionaries')
    if set(rgb_features) != set(thermal_features):
        raise ValueError('RGB/T backbone feature keys differ')
    if set(rgb_features) != set(EXPECTED_FEATURES):
        raise ValueError(f'Expected audited p2-p6 feature keys, got {list(rgb_features)}')
    result = {}
    for key, rgb in rgb_features.items():
        thermal = thermal_features[key]
        if not isinstance(rgb, torch.Tensor) or not isinstance(thermal, torch.Tensor):
            raise TypeError(f'Backbone feature {key} is not a Tensor')
        if rgb.ndim != 4 or rgb.shape != thermal.shape:
            raise ValueError(f'Feature geometry mismatch at {key}: {tuple(rgb.shape)} vs {tuple(thermal.shape)}')
        if rgb.device != thermal.device or rgb.dtype != thermal.dtype:
            raise ValueError(f'Feature dtype/device mismatch at {key}')
        if rgb.dtype != torch.float32:
            raise ValueError(f'APE RGB-T requires FP32, got {rgb.dtype} at {key}')
        result[key] = rgb + thermal
    return result


class _PairedAugmentation:
    """Delegate the original transform; record exactly its transformed T input."""
    def __init__(self, original_aug, thermal_input, state):
        self.original_aug = original_aug
        self.thermal_input = thermal_input
        self.state = state

    def get_transform(self, image):
        if self.state['augmentation_calls']:
            raise RuntimeError('Unexpected second augmentation call in one RGB-T forward')
        transform = self.original_aug.get_transform(image)
        thermal = transform.apply_image(self.thermal_input)
        self.state['thermal_image'] = torch.as_tensor(
            thermal.astype('float32').transpose(2, 0, 1))
        self.state['augmentation_calls'] += 1
        self.state['transform_class'] = type(transform).__name__
        self.state['transform_parameters'] = {
            key: int(getattr(transform, key))
            for key in ('h', 'w', 'new_h', 'new_w') if hasattr(transform, key)}
        return transform


class APEPairedPredictor:
    """Native DefaultPredictor plus raw RGB/T backbone sum; batch size one.

    All hook handles and the temporary augmentation delegate are removed in a
    finally block. The adapter rejects concurrent/reentrant calls rather than
    allowing a pending thermal tensor to leak into another inference.
    """
    def __init__(self, cfg):
        from ape.engine.defaults import DefaultPredictor
        self.predictor = DefaultPredictor(cfg)
        self.model = self.predictor.model
        self.model.eval()
        self.model.requires_grad_(False)
        self.vision = getattr(self.model, 'model_vision', self.model)
        if not hasattr(self.vision, 'backbone') or not hasattr(self.vision, 'preprocess_image'):
            raise TypeError('APE model lacks audited model_vision/backbone/preprocess_image binding')
        self.backbone = self.vision.backbone
        if tuple(self.vision.neck.in_features) != EXPECTED_FEATURES:
            raise ValueError(f'Unexpected APE neck inputs: {self.vision.neck.in_features}')
        floating = {str(p.dtype) for p in self.model.parameters() if p.is_floating_point()}
        if floating != {'torch.float32'}:
            raise ValueError(f'Expected all floating parameters FP32, got {floating}')
        if self.vision.pixel_mean.dtype != torch.float32:
            raise ValueError('Native APE normalization buffers are not FP32')
        self._parameter_signature = self._parameters()
        self._call_lock = threading.Lock()
        self.last_fusion_audit = None

    def _parameters(self):
        return tuple((name, id(p), tuple(p.shape), str(p.dtype), str(p.device),
                      bool(p.requires_grad), p._version)
                     for name, p in self.model.named_parameters())

    def __call__(self, rgb_bgr, thermal_repeated, caption):
        validate_pair(rgb_bgr, thermal_repeated)
        if not isinstance(caption, str):
            raise TypeError('caption must be the already prepared native REC expression')
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant APE RGB-T calls are not supported')
        handles = []
        original_aug = self.predictor.aug
        state = dict(augmentation_calls=0, thermal_backbone_calls=0,
                     rgb_backbone_calls=0, fusion_calls=0, top_model_calls=0)
        self.last_fusion_audit = None
        try:
            if self.model.training or self.vision.training or self.backbone.training:
                raise RuntimeError('APE RGB-T predictor must remain in eval mode')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('Model parameters changed before RGB-T inference')
            # DefaultPredictor applies this same BGR->RGB conversion to RGB.
            t_input = (thermal_repeated[:, :, ::-1]
                       if self.predictor.input_format == 'RGB' else thermal_repeated)
            self.predictor.aug = _PairedAugmentation(original_aug, t_input, state)

            def prepare_thermal(_module, arguments):
                state['top_model_calls'] += 1
                if state['top_model_calls'] != 1:
                    raise RuntimeError('Unexpected repeated top-level APE model forward')
                batch = arguments[0]
                if len(batch) != 1 or 'thermal_image' not in state:
                    raise RuntimeError('Expected one native transformed RGB image and matching T image')
                rgb_input = batch[0]['image']
                thermal_input = state.pop('thermal_image')
                if tuple(rgb_input.shape) != tuple(thermal_input.shape):
                    raise ValueError('RGB/T native transformed image shapes differ')
                t_images = self.vision.preprocess_image([{'image': thermal_input}])
                r_images = self.vision.preprocess_image(batch)
                if (t_images.image_sizes != r_images.image_sizes
                        or t_images.tensor.shape != r_images.tensor.shape
                        or t_images.tensor.dtype != r_images.tensor.dtype
                        or t_images.tensor.device != r_images.tensor.device):
                    raise ValueError('RGB/T native normalization/padding geometry differs')
                state['preprocessed_shape'] = list(r_images.tensor.shape)
                state['image_sizes'] = [list(s) for s in r_images.image_sizes]
                state['normalization_dtype'] = str(t_images.tensor.dtype)
                state['thermal_backbone_calls'] += 1
                # Hook is installed only AFTER this thermal call: no recursive
                # summation and no second set of learned modules/parameters.
                state['thermal_features'] = self.backbone(t_images.tensor)
                del r_images, t_images

                def add_thermal(_backbone, _inputs, rgb_features):
                    state['rgb_backbone_calls'] += 1
                    if state['fusion_calls']:
                        raise RuntimeError('Backbone called repeatedly inside one native APE forward')
                    if list(_inputs[0].shape) != state['preprocessed_shape']:
                        raise ValueError('Native RGB backbone input geometry changed')
                    thermal_features = state.pop('thermal_features')
                    fused = raw_add_features(rgb_features, thermal_features)
                    state['fusion_calls'] += 1
                    state['feature_shapes'] = {k: list(v.shape) for k, v in fused.items()}
                    state['feature_dtypes'] = {k: str(v.dtype) for k, v in fused.items()}
                    state['feature_devices'] = {k: str(v.device) for k, v in fused.items()}
                    return fused
                handles.append(self.backbone.register_forward_hook(add_thermal))

            handles.append(self.model.register_forward_pre_hook(prepare_thermal))
            with torch.inference_mode():
                result = self.predictor(rgb_bgr, caption)
            if any(state[k] != 1 for k in ('augmentation_calls', 'thermal_backbone_calls',
                                          'rgb_backbone_calls', 'fusion_calls', 'top_model_calls')):
                raise RuntimeError('APE RGB-T did not execute exactly two backbone and one downstream forwards')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('Model parameter identity/version changed during RGB-T inference')
            self.last_fusion_audit = {
                key: value for key, value in state.items()
                if key not in ('thermal_features', 'thermal_image')}
            self.last_fusion_audit.update(
                operator='F_RGB + F_T (no division by two)', precision='FP32',
                shared_backbone_instance=True, frozen_parameters=True,
                parameter_identity_shape_dtype_device_version_unchanged=True,
                parameter_tensor_count=len(self._parameter_signature),
                raw_size_hw=list(rgb_bgr.shape[:2]),
                geometry='same native transform, normalization, ImageList padding; one mask/position branch',
                text='native DefaultPredictor text_prompt, supplied once',
                input_format=self.predictor.input_format)
            return result
        finally:
            for handle in reversed(handles):
                handle.remove()
            self.predictor.aug = original_aug
            state.pop('thermal_features', None)
            state.pop('thermal_image', None)
            self._call_lock.release()
