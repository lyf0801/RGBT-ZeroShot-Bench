"""Frozen Artemis RGB-T adapter: sum native post-merger visual tuples only.

The original Artemis loader, author grounding prompt, processor, generation and
answer-coordinate convention remain in use. No vendor or environment is edited.
"""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import threading

import numpy as np
from PIL import Image
import torch

from artemis_runtime_zenith import Runtime as SingleImageRuntime


def validate_thermal(array, rgb_size):
    if not isinstance(array, np.ndarray) or array.dtype != np.uint8:
        raise ValueError('Thermal input must be a uint8 numpy array')
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) <= 0:
        raise ValueError('Thermal input must be nonempty three-channel HWC')
    if (array.shape[1], array.shape[0]) != tuple(rgb_size):
        raise ValueError(f'RGB/T raw dimensions differ: {rgb_size} vs {array.shape}')
    if not (np.array_equal(array[..., 0], array[..., 1])
            and np.array_equal(array[..., 0], array[..., 2])):
        raise ValueError('Thermal channels must copy the same stored first channel')


def raw_add_visual_tuples(rgb, thermal):
    if not isinstance(rgb, tuple) or not isinstance(thermal, tuple):
        raise TypeError('Audited Artemis image features must return tuples')
    if len(rgb) != 1 or len(thermal) != 1:
        raise ValueError('Exactly one corresponding logical image is required')
    fused = []
    for r, t in zip(rgb, thermal):
        if not isinstance(r, torch.Tensor) or not isinstance(t, torch.Tensor):
            raise TypeError('Image features must be continuous tensors')
        if r.ndim != 2 or r.shape != t.shape:
            raise ValueError('RGB/T feature token order/shape mismatch')
        if r.dtype != t.dtype or r.device != t.device or not r.is_floating_point():
            raise ValueError('RGB/T feature dtype/device mismatch')
        fused.append(r + t)
    return tuple(fused)


@contextmanager
def paired_image_features(image_model, thermal_inputs, rgb_inputs, state):
    """Temporarily override the instance boundary, never the model class/source.

    Thermal encoding happens before installing the RGB override. During cached
    generation the visual path must be called exactly once; a second call is a
    protocol error instead of silently recomputing/readding the wrong features.
    """
    for field in ('input_ids', 'attention_mask', 'image_grid_thw'):
        if field not in rgb_inputs or field not in thermal_inputs:
            raise ValueError(f'Missing native paired input metadata: {field}')
        if not torch.equal(rgb_inputs[field], thermal_inputs[field]):
            raise ValueError(f'RGB/T native metadata mismatch: {field}')
    if rgb_inputs['image_grid_thw'].shape != (1, 3):
        raise ValueError('Expected one still-image grid per modality')
    if rgb_inputs['pixel_values'].shape != thermal_inputs['pixel_values'].shape:
        raise ValueError('RGB/T packed patch shape mismatch')
    original = image_model.get_image_features
    previous = image_model.__dict__.get('get_image_features')
    had_instance_override = 'get_image_features' in image_model.__dict__
    thermal = original(thermal_inputs['pixel_values'], thermal_inputs['image_grid_thw'])
    state['thermal_encoder_calls'] += 1
    state['processed_grid_thw'] = rgb_inputs['image_grid_thw'].detach().cpu().tolist()
    state['packed_patch_shape'] = list(rgb_inputs['pixel_values'].shape)
    state['thermal_feature_shapes'] = [list(t.shape) for t in thermal]

    def fused_get_image_features(pixel_values, image_grid_thw=None):
        if state['rgb_encoder_calls']:
            raise RuntimeError('Unexpected second visual encoding during cached generation')
        if image_grid_thw is None or not torch.equal(image_grid_thw, rgb_inputs['image_grid_thw']):
            raise ValueError('Generation changed native RGB image grid')
        if pixel_values.shape != rgb_inputs['pixel_values'].shape:
            raise ValueError('Generation changed native RGB packed patch shape')
        rgb = original(pixel_values, image_grid_thw)
        state['rgb_encoder_calls'] += 1
        fused = raw_add_visual_tuples(rgb, thermal)
        state['fusion_calls'] += 1
        state['feature_shapes'] = [list(t.shape) for t in fused]
        state['feature_dtypes'] = [str(t.dtype) for t in fused]
        state['feature_devices'] = [str(t.device) for t in fused]
        return fused
    image_model.get_image_features = fused_get_image_features
    try:
        yield
    finally:
        if had_instance_override:
            image_model.get_image_features = previous
        else:
            delattr(image_model, 'get_image_features')


class Runtime(SingleImageRuntime):
    def __init__(self, checkpoint, device, root):
        # Parent owns the exact single-modal loading/strict loading_info checks.
        super().__init__(checkpoint, device, root)
        self.model.eval().requires_grad_(False)
        image_model = getattr(self.model, 'model', None)
        if image_model is None or not callable(getattr(image_model, 'get_image_features', None)):
            raise TypeError('Actual Artemis backend lacks audited Qwen2_5_VLModel.get_image_features')
        self._parameter_signature = self._parameters()
        self._call_lock = threading.Lock()
        self.last_fusion_audit = None
        self.loading = dict(self.loading, input_modality='RGB+T', fusion='raw F_RGB + F_T after native visual merger',
                            frozen_weights=True, no_new_learned_layers=True)

    def _parameters(self):
        return tuple((name, id(p), tuple(p.shape), str(p.dtype), str(p.device),
                      bool(p.requires_grad), p._version)
                     for name, p in self.model.named_parameters())

    def __call__(self, rgb_path, thermal_repeated3, phrase):
        from qwen_vl_utils import process_vision_info
        with Image.open(rgb_path) as image:
            width, height = image.size
        validate_thermal(thermal_repeated3, (width, height))
        if not isinstance(phrase, str):
            raise TypeError('REC expression must be a string')
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant Artemis RGB-T calls are unsupported')
        self.last_fusion_audit = None
        state = dict(thermal_encoder_calls=0, rgb_encoder_calls=0, fusion_calls=0)
        try:
            if self.model.training or self._parameters() != self._parameter_signature:
                raise RuntimeError('Frozen Artemis model parameters or eval state changed')
            prompt = self.build_prompt(phrase, 'grounding')
            rgb_messages = [dict(role='user', content=[dict(type='image', image=str(rgb_path)), dict(type='text', text=prompt)])]
            thermal_messages = [dict(role='user', content=[dict(type='image', image=Image.fromarray(thermal_repeated3, mode='RGB')), dict(type='text', text=prompt)])]
            text = self.processor.apply_chat_template(rgb_messages, tokenize=False, add_generation_prompt=True)
            t_text = self.processor.apply_chat_template(thermal_messages, tokenize=False, add_generation_prompt=True)
            if text != t_text:
                raise ValueError('Native RGB/T chat text differs')
            rgb_images, rgb_videos = process_vision_info(rgb_messages)
            thermal_images, thermal_videos = process_vision_info(thermal_messages)
            if rgb_videos or thermal_videos or len(rgb_images) != 1 or len(thermal_images) != 1:
                raise ValueError('Exactly one native still image per modality is required')
            if rgb_images[0].size != thermal_images[0].size:
                raise ValueError('RGB/T native image preprocessing geometry differs')
            inputs = self.processor(text=[text], images=rgb_images, videos=rgb_videos, padding=True,
                                    return_tensors='pt').to(self.device, dtype=torch.bfloat16)
            t_inputs = self.processor(text=[text], images=thermal_images, videos=thermal_videos, padding=True,
                                      return_tensors='pt').to(self.device, dtype=torch.bfloat16)
            merge_size = int(self.model.model.visual.spatial_merge_size)
            expected_tokens = int(inputs.image_grid_thw[0].prod().item()) // merge_size**2
            actual_tokens = int((inputs.input_ids == self.model.config.image_token_id).sum().item())
            if expected_tokens != actual_tokens:
                raise ValueError('One logical image placeholder token count does not match visual grid')
            gh, gw = map(int, inputs.image_grid_thw[0][-2:].tolist())
            ih, iw = gh * 14, gw * 14  # Identical to the established Artemis native pixels decoder.
            with torch.inference_mode():
                with paired_image_features(self.model.model, t_inputs, inputs, state):
                    out = self.model.generate(**inputs, use_cache=True, max_new_tokens=1024, do_sample=False)
            if any(state[k] != 1 for k in ('thermal_encoder_calls', 'rgb_encoder_calls', 'fusion_calls')):
                raise RuntimeError('Expected one RGB encoding, one T encoding and one raw fusion')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('Artemis model parameters changed during paired inference')
            raw = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
            # Byte-for-byte semantic policy of the existing Artemis RGB/T runtime:
            # parse <answer>, convert processed-image pixels to original, first valid box.
            answer = re.search(r'<answer>(.*?)</answer>', raw, re.S)
            boxes = []
            if answer:
                try:
                    value = json.loads(answer.group(1))
                    value = [value] if isinstance(value, dict) else value
                    for item in value:
                        b = list(map(float, item['bbox']))
                        b = [b[0]*width/iw, b[1]*height/ih, b[2]*width/iw, b[3]*height/ih]
                        if all(math.isfinite(x) for x in b) and 0 <= b[0] < b[2] <= width and 0 <= b[1] < b[3] <= height:
                            boxes.append(b)
                except (ValueError, TypeError, KeyError):
                    pass
            audit = dict(state, operator='F_RGB + F_T; no divide by two', shared_visual_weights=True,
                         frozen_parameters=True, parameter_identity_shape_dtype_device_version_unchanged=True,
                         raw_size_wh=[width, height], native_processed_size_wh=[iw, ih],
                         image_placeholder_tokens=expected_tokens, logical_images_to_language=1,
                         text='unchanged author Artemis grounding prompt once',
                         generation='unchanged greedy, max_new_tokens=1024, use_cache=True',
                         metadata='equal grid/patch geometry/text token ids/attention_mask; keep one copy')
            self.last_fusion_audit = audit
            return dict(pred_xyxy=boxes[0] if boxes else None, candidate_boxes=boxes, response=raw,
                        parse_error=None if boxes else 'invalid_final_answer', processed_size=[iw, ih], fusion_audit=audit)
        finally:
            self._call_lock.release()
