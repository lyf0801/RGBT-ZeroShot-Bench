"""Frozen CogAgent RGB-T raw feature sums at both native visual boundaries.

Project adaptation, not an author-native RGB-T checkpoint. The same native
224 EVA/GLU and 1120 cross-vision weights separately encode both modalities;
their complete corresponding output tokens are raw-added before one LLM
prefill. Native BOI/EOI and visual positional contributions are included in each
branch and therefore in the raw sum. No averaging or learned layers are added.
"""
from contextlib import contextmanager
import threading
import time

import numpy as np
from PIL import Image
import torch

from cogagent_runtime_zenith import Runtime as NativeRuntime, PROMPT, parse_boxes

FUSION_POLICY = 'cogagent-rgbt-low224-cross1120-native-output-raw-sum-v1'


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('RGB must be original-size PIL RGB')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be stored uint8 first channel repeated3')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or min(thermal.shape[:2]) <= 0:
        raise ValueError('Thermal must be nonempty HWC3')
    if rgb.size != (thermal.shape[1], thermal.shape[0]):
        raise ValueError('RGB/T original geometry differs; no silent resize or registration')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1])
            and np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('Thermal channels must be identical')


def raw_add(a, b, name):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError(f'{name}: expected native tensor outputs')
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError(f'{name}: visual feature shape/dtype/device differs')
    if a.ndim != 3 or not torch.is_floating_point(a):
        raise ValueError(f'{name}: expected floating [B,N,D] visual tokens')
    return a + b


def _restore(obj, name, existed, previous):
    if existed:
        setattr(obj, name, previous)
    else:
        delattr(obj, name)


@contextmanager
def paired_visual_features(native, thermal_low, thermal_high, state, debug_capture=None):
    """Scope two native encoder method overrides; never touch shared classes."""
    original_low = native.encode_images
    original_high = native.encode_cross_images
    previous = {name: (name in native.__dict__, native.__dict__.get(name))
                for name in ('encode_images', 'encode_cross_images')}

    def fuse(name, original, thermal):
        def encode(rgb):
            key = name + '_fusion_calls'
            if state[key]:
                raise RuntimeError(f'Unexpected repeated native {name} encoding')
            rgb_features = original(rgb)
            state['rgb_' + name + '_encoder_calls'] += 1
            thermal_features = original(thermal)
            state['thermal_' + name + '_encoder_calls'] += 1
            result = raw_add(rgb_features, thermal_features, name)
            state[key] += 1
            state[name + '_feature_shape'] = list(result.shape)
            state[name + '_feature_dtype'] = str(result.dtype)
            if debug_capture is not None:
                debug_capture(name, rgb_features, thermal_features, result)
            return result
        return encode

    native.encode_images = fuse('low224', original_low, thermal_low)
    native.encode_cross_images = fuse('cross1120', original_high, thermal_high)
    try:
        yield
    finally:
        for name, (existed, value) in previous.items():
            _restore(native, name, existed, value)


class Runtime(NativeRuntime):
    """Unchanged strict native loader and generation, paired raw visual sums."""
    def __init__(self, checkpoint, device, root):
        target = torch.device(device)
        if target.type != 'cuda' or target.index is None:
            raise ValueError('Use explicit logical CUDA device cuda:N')
        if torch.cuda.current_device() != target.index:
            raise RuntimeError('Evaluator must bind torch.cuda.set_device before runtime loading')
        super().__init__(checkpoint, device, root)
        if next(self.model.parameters()).dtype != torch.bfloat16:
            raise ValueError('Native CogAgent weights must stay bfloat16')
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('RGB-T requires all existing model weights frozen')
        self._lock = threading.Lock()
        self.last_fusion_audit = {}
        self.debug_capture = None
        self.loading.update(fusion_policy=FUSION_POLICY,
            fusion='raw low224 and cross1120 native encoder outputs RGB+T before one language prefill',
            visual_special_tokens='native BOI/EOI and positional terms included in each complete per-modality feature',
            frozen=True, current_cuda_device=torch.cuda.current_device())

    def __call__(self, rgb, thermal_repeated, expression):
        validate_pair(rgb, thermal_repeated)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('CogAgent RGB-T runtime is not reentrant')
        state = {name: 0 for name in ('rgb_low224_encoder_calls', 'thermal_low224_encoder_calls',
            'rgb_cross1120_encoder_calls', 'thermal_cross1120_encoder_calls',
            'low224_fusion_calls', 'cross1120_fusion_calls', 'low_vision_module_calls',
            'cross_vision_module_calls', 'language_prefill_calls', 'language_forward_calls')}
        state.update(fusion_policy=FUSION_POLICY, device=str(self.device),
                     cuda_current_device=torch.cuda.current_device())
        self.last_fusion_audit = state
        handles = []
        native = self.model.model
        had_llm = 'llm_forward' in native.__dict__
        previous_llm = native.__dict__.get('llm_forward')
        original_llm = native.llm_forward
        llm_overridden = False
        try:
            if torch.cuda.current_device() != self.device.index:
                raise RuntimeError('Current CUDA device changed after CogAgent loading')
            thermal = Image.fromarray(thermal_repeated, mode='RGB')
            query = PROMPT.format(expression=expression)
            conversations = [self.model.build_conversation_input_ids(self.tokenizer,
                query=query, history=[], images=[image], template_version='chat')
                for image in (rgb, thermal)]
            rgb_conv, thermal_conv = conversations
            for key in ('input_ids', 'token_type_ids', 'attention_mask'):
                if not torch.equal(rgb_conv[key], thermal_conv[key]):
                    raise ValueError(f'Native RGB/T text metadata differs: {key}')
            for conv in conversations:
                if len(conv['images']) != 1 or len(conv['cross_images']) != 1:
                    raise ValueError('Native CogAgent expects exactly one paired image per branch')
                if list(conv['images'][0].shape) != [3, 224, 224] or list(conv['cross_images'][0].shape) != [3, 1120, 1120]:
                    raise ValueError('Native CogAgent224/1120 preprocessing changed')
            inputs = {k: rgb_conv[k].unsqueeze(0).to(self.device)
                      for k in ('input_ids', 'token_type_ids', 'attention_mask')}
            low = [[rgb_conv['images'][0].to(self.device, dtype=torch.bfloat16)]]
            high = [[rgb_conv['cross_images'][0].to(self.device, dtype=torch.bfloat16)]]
            thermal_low = [[thermal_conv['images'][0].to(self.device, dtype=torch.bfloat16)]]
            thermal_high = [[thermal_conv['cross_images'][0].to(self.device, dtype=torch.bfloat16)]]
            inputs.update(images=low, cross_images=high)
            length = inputs['input_ids'].shape[1]
            extra = dict(query=query, prompt=query,
                processor_image_shapes=[[3, 224, 224], [3, 1120, 1120]], input_tokens=length)
            state['paired_text_metadata_equal'] = True
            if length >= 2048:
                state['skipped_context_limit'] = True
                return dict(pred_xyxy=None, candidate_boxes=[], normalized_boxes=[],
                    raw_answer='', response='', parse_error='input_reaches_official_2048_context_limit',
                    output_tokens=0, **extra)

            def count(name):
                def hook(module, args):
                    state[name] += 1
                return hook
            handles.append(native.vision.register_forward_pre_hook(count('low_vision_module_calls')))
            handles.append(native.cross_vision.register_forward_pre_hook(count('cross_vision_module_calls')))
            def llm_forward(*args, **kwargs):
                state['language_forward_calls'] += 1
                if kwargs.get('past_key_values') is None and kwargs.get('inputs_embeds') is not None:
                    state['language_prefill_calls'] += 1
                return original_llm(*args, **kwargs)
            native.llm_forward = llm_forward
            llm_overridden = True
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            with torch.inference_mode(), paired_visual_features(native, thermal_low, thermal_high,
                    state, self.debug_capture):
                ids = self.model.generate(**inputs, max_length=2048, temperature=0.9, do_sample=False)
            torch.cuda.synchronize(self.device)
            seconds = time.perf_counter() - started
            expected = dict(rgb_low224_encoder_calls=1, thermal_low224_encoder_calls=1,
                rgb_cross1120_encoder_calls=1, thermal_cross1120_encoder_calls=1,
                low224_fusion_calls=1, cross1120_fusion_calls=1,
                low_vision_module_calls=2, cross_vision_module_calls=2, language_prefill_calls=1)
            if any(state[k] != value for k, value in expected.items()):
                raise RuntimeError(f'Native paired call counts differ: {state}')
            answer = self.tokenizer.decode(ids[0, length:], skip_special_tokens=False)
            response = answer.split('</s>')[0]
            return dict(**parse_boxes(response, rgb.width, rgb.height), raw_answer=answer,
                response=response, output_tokens=ids.shape[1]-length, generation_seconds=seconds,
                process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device), **extra)
        finally:
            if llm_overridden:
                _restore(native, 'llm_forward', had_llm, previous_llm)
            for handle in handles:
                handle.remove()
            self._lock.release()
