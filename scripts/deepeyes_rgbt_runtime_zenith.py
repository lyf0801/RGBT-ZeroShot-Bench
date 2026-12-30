"""DeepEyes RGB-T feature addition with the benchmark REC adapter.

The benchmark adds RGB-T support to the single-image model.
Native vision (including merger and spatial reverse reorder) runs twice;
its two outputs are added before the original language image-token scatter.
Reuse the single-image loader, prompt, coordinate units and parser.
"""
from contextlib import contextmanager
import threading
import time

import numpy as np
from PIL import Image
import torch

from deepeyes_runtime import Runtime as AlignedRuntime
from deepeyes_runtime import MAX_NEW_TOKENS, parse_boxes
from rec_prompts_and_boxes import TASK_TEMPLATE, task_prompt

PROMPT = TASK_TEMPLATE


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('RGB input must be an original-size RGB PIL image')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal input must be a uint8 HWC3 numpy array')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or min(thermal.shape[:2]) < 1:
        raise ValueError('Thermal input must have three nonempty channels')
    if (thermal.shape[1], thermal.shape[0]) != rgb.size:
        raise ValueError('Original RGB/T geometry must match; no external resize')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1]) and
            np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('Thermal channels must repeat the stored first channel')


def validate_native_inputs(rgb, thermal, merge_size):
    for key in ('input_ids', 'attention_mask', 'image_grid_thw'):
        if key not in rgb or key not in thermal or not torch.equal(rgb[key], thermal[key]):
            raise ValueError(f'RGB/T native metadata mismatch: {key}')
    grid = rgb['image_grid_thw']
    if tuple(grid.shape) != (1, 3) or int(grid[0, 0]) != 1:
        raise ValueError('Exactly one native still-image grid per modality required')
    if any(int(value) <= 0 for value in grid[0]):
        raise ValueError('Native image grid must be positive')
    if any(int(value) % merge_size for value in grid[0, 1:]):
        raise ValueError('Native spatial grid must be divisible by merge size')
    for key in ('pixel_values',):
        if key not in rgb or key not in thermal or rgb[key].shape != thermal[key].shape:
            raise ValueError(f'RGB/T native packed patch shape mismatch: {key}')
    if rgb['pixel_values'].shape[0] != int(grid.prod()):
        raise ValueError('Packed native patch count disagrees with image grid')
    return int(grid.prod()) // (merge_size * merge_size)


def raw_sum(rgb, thermal):
    if not isinstance(rgb, torch.Tensor) or not isinstance(thermal, torch.Tensor):
        raise TypeError('Native visual outputs must be tensors')
    if rgb.ndim != 2 or rgb.shape != thermal.shape:
        raise ValueError('Native projected visual shape/order mismatch')
    if rgb.device != thermal.device or rgb.dtype != thermal.dtype or not rgb.is_floating_point():
        raise ValueError('Native projected visual dtype/device mismatch')
    return rgb + thermal


@contextmanager
def scoped_forward(module, replacement):
    had_override = 'forward' in module.__dict__
    previous = module.__dict__.get('forward')
    module.forward = replacement
    try:
        yield
    finally:
        if had_override:
            module.forward = previous
        else:
            delattr(module, 'forward')


@contextmanager
def paired_visual(model, rgb_inputs, thermal_inputs, state, debug_capture=None):
    """Scope the actual native visual module, never its class/vendor source."""
    visual = model.visual
    merge_size = int(model.config.vision_config.spatial_merge_size)
    token_count = validate_native_inputs(rgb_inputs, thermal_inputs, merge_size)
    if int((rgb_inputs['input_ids'] == model.config.image_token_id).sum()) != token_count:
        raise ValueError('Native image placeholder count disagrees with merged grid')
    original = visual.forward
    thermal = visual(thermal_inputs['pixel_values'].type(visual.dtype),
                     grid_thw=thermal_inputs['image_grid_thw'])
    state['thermal_encoder_calls'] += 1

    def fused_forward(hidden_states, grid_thw):
        if state['rgb_encoder_calls']:
            raise RuntimeError('Unexpected repeated visual encoding during cached generation')
        if hidden_states.shape != rgb_inputs['pixel_values'].shape or not torch.equal(grid_thw, rgb_inputs['image_grid_thw']):
            raise ValueError('Generation changed native RGB geometry')
        rgb = original(hidden_states, grid_thw=grid_thw)
        state['rgb_encoder_calls'] += 1
        fused = raw_sum(rgb, thermal)
        if fused.shape != (token_count, int(model.config.hidden_size)):
            raise ValueError('Native visual output differs from language token dimension')
        state['fusion_calls'] += 1
        state['feature_shape'] = list(fused.shape)
        state['feature_dtype'] = str(fused.dtype)
        state['feature_device'] = str(fused.device)
        state['_fused'] = fused
        if debug_capture is not None:
            debug_capture('native_visual_output', rgb, thermal, fused)
        return fused

    def language_input(module, args, kwargs):
        embeds = kwargs.get('inputs_embeds')
        # The native first forward supplies the entire prompt via inputs_embeds.
        # Cache-only autoregressive steps contain one new token, no image slots.
        if embeds is None or embeds.shape[1] != rgb_inputs['input_ids'].shape[1]:
            return
        if state['language_prefill_calls']:
            raise RuntimeError('Unexpected repeated native language prefill')
        state['language_prefill_calls'] += 1
        if '_fused' not in state:
            raise RuntimeError('Language prefill occurred before visual fusion')
        mask = rgb_inputs['input_ids'] == model.config.image_token_id
        actual = embeds[mask]
        expected = state['_fused'].to(device=embeds.device, dtype=embeds.dtype)
        if actual.shape != expected.shape or not torch.equal(actual, expected):
            raise ValueError('Actual language image slots differ from raw RGB+T sum')
        state['native_assembly_checks'] += 1
        state['language_visual_shape'] = list(actual.shape)
        state['language_visual_dtype'] = str(actual.dtype)

    handle = model.model.register_forward_pre_hook(language_input, with_kwargs=True)
    try:
        with scoped_forward(visual, fused_forward):
            yield
    finally:
        handle.remove()


class Runtime(AlignedRuntime):
    def __init__(self, checkpoint, device, root):
        device = torch.device(device)
        if device.type != 'cuda' or device.index is None:
            raise ValueError('DeepEyes RGB-T requires an explicit local CUDA device')
        torch.cuda.set_device(device)
        super().__init__(checkpoint, device, root)
        if not callable(getattr(getattr(self.model, 'visual', None), 'forward', None)):
            raise TypeError('Expected the current DeepEyes Qwen2.5-VL native visual module')
        if not callable(getattr(getattr(self.model, 'model', None), 'register_forward_pre_hook', None)):
            raise TypeError('Expected native Qwen2.5-VL language model boundary')
        self._call_lock = threading.Lock()
        self._parameter_signature = self._parameters()
        self.last_fusion_audit = None
        self.debug_capture = None
        self.loading = dict(self.loading, input_modality='RGB+T',
                            fusion='raw F_RGB + F_T after native visual merger and reverse spatial reorder',
                            aligned_rec_runtime='deepeyes_runtime.py',
                            frozen_weights=True, no_new_learned_layers=True,
                            coordinate_contract='processed native image pixels, identical to aligned DeepEyes REC adaptation',
                            output_selection='current aligned strict unique final JSON box; no union/GT selection')

    def _parameters(self):
        return tuple((name, id(p), tuple(p.shape), str(p.dtype), str(p.device),
                      bool(p.requires_grad), p._version) for name, p in self.model.named_parameters())

    def __call__(self, rgb, thermal, expression):
        validate_pair(rgb, thermal)
        query = task_prompt(expression)
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant DeepEyes RGB-T calls are unsupported')
        state = dict(rgb_encoder_calls=0, thermal_encoder_calls=0, fusion_calls=0,
                     language_prefill_calls=0, native_assembly_checks=0)
        self.last_fusion_audit = None
        try:
            torch.cuda.set_device(self.device)
            if torch.cuda.current_device() != self.device.index:
                raise RuntimeError('Current CUDA device differs from the DeepEyes replica device')
            if self.model.training or self._parameters() != self._parameter_signature:
                raise RuntimeError('Frozen DeepEyes eval parameters changed')
            frames = (rgb, Image.fromarray(thermal, mode='RGB'))
            chats = []
            inputs = []
            for frame in frames:
                messages = [dict(role='user', content=[dict(type='text', text=query),
                                                     dict(type='image', image=frame)])]
                prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                chats.append(prompt)
                inputs.append(self.processor(text=[prompt], images=[frame], padding=True, return_tensors='pt').to(self.device))
            if chats[0] != chats[1]:
                raise ValueError('Native RGB/T rendered chat differs')
            grid = inputs[0]['image_grid_thw'][0]
            patch = int(self.processor.image_processor.patch_size)
            ih, iw = int(grid[1]) * patch, int(grid[2]) * patch
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            with torch.inference_mode(), paired_visual(self.model, inputs[0], inputs[1], state, self.debug_capture):
                generated = self.model.generate(**inputs[0], max_new_tokens=MAX_NEW_TOKENS,
                                                do_sample=False, num_beams=1, use_cache=True)
            torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - start
            expected_counts = dict(rgb_encoder_calls=1, thermal_encoder_calls=1, fusion_calls=1,
                                   language_prefill_calls=1, native_assembly_checks=1)
            if any(state[k] != v for k, v in expected_counts.items()):
                raise RuntimeError(f'Unexpected DeepEyes fusion counts: {state}')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('Frozen DeepEyes parameters changed during generation')
            answer_ids = generated[:, inputs[0].input_ids.shape[1]:]
            response = self.processor.batch_decode(answer_ids, skip_special_tokens=True,
                                                  clean_up_tokenization_spaces=False)[0]
            self.last_fusion_audit = {key: value for key, value in state.items() if not key.startswith('_')}
            self.last_fusion_audit.update(operation='F_RGB + F_T',
                fusion_boundary='native visual.forward output AFTER merger and reverse spatial reorder, BEFORE language masked_scatter',
                processed_grid_thw=inputs[0]['image_grid_thw'].detach().cpu().tolist(),
                native_position_embeddings='both modalities encoded independently; both contributions retained',
                current_cuda_device=int(torch.cuda.current_device()), all_parameters_frozen=True)
            return dict(**parse_boxes(response, rgb.width, rgb.height, iw, ih),
                        response=response, raw_answer=response, query=query, rendered_chat_prompt=chats[0],
                        original_size=[rgb.width, rgb.height], processed_size=[iw, ih],
                        image_grid_thw=inputs[0]['image_grid_thw'].tolist(),
                        processor_tensor_shapes={k: list(v.shape) for k, v in inputs[0].items() if torch.is_tensor(v)},
                        thermal_processor_tensor_shapes={k: list(v.shape) for k, v in inputs[1].items() if torch.is_tensor(v)},
                        input_tokens=int(inputs[0].input_ids.shape[1]), output_tokens=int(answer_ids.shape[1]),
                        truncated=int(answer_ids[0, -1]) != self.model.generation_config.eos_token_id if answer_ids.shape[1] else True,
                        generation_seconds=elapsed,
                        process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                        process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        finally:
            state.pop('_fused', None)
            self._call_lock.release()
