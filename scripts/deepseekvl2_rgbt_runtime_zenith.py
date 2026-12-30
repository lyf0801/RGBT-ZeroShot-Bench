"""Frozen DeepSeek-VL2 RGB-T extension of the current native RGB/T runtime.

The native all-tile projector output is raw RGB+T; global/local rearrangement,
image newlines, view separator and language embedding insertion run once.
No old single-modal source, vendor implementation or weight is edited.
"""
from contextlib import contextmanager
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from deepseekvl2_runtime import DeepSeekVL2Runtime, parse_grounded_box


def conversation_for(expression, image='original-frame.png'):
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError('A nonempty original referring expression is required')
    return [dict(role='<|User|>', content=f'<image>\n<|ref|>{expression}<|/ref|>.', images=[image]),
            dict(role='<|Assistant|>', content='')]


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('Original RGB must be an RGB PIL image')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be a stored uint8 first-channel repeat3 array')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or min(thermal.shape[:2]) <= 0:
        raise ValueError('Thermal must have nonempty HWC3 shape')
    if (thermal.shape[1], thermal.shape[0]) != rgb.size:
        raise ValueError('Original paired geometry differs; external resizing is forbidden')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1]) and
            np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('Thermal channels must repeat the original first channel')


def validate_native_inputs(rgb, thermal):
    for name in ('input_ids', 'attention_mask', 'images_seq_mask', 'images_spatial_crop'):
        if not torch.equal(rgb[name], thermal[name]):
            raise ValueError(f'Native paired metadata differs: {name}')
    if rgb.sft_format != thermal.sft_format:
        raise ValueError('Native paired rendered conversation differs')
    crop = rgb.images_spatial_crop
    if tuple(crop.shape) != (1, 1, 2) or not bool((crop > 0).all()):
        raise ValueError('Exactly one still image and positive native tile grid required')
    tiles = 1 + int(crop.prod())
    if rgb.images.shape != thermal.images.shape or rgb.images.ndim != 5:
        raise ValueError('Native paired image tile shapes differ')
    if rgb.images.shape[0] != 1 or rgb.images.shape[1] != tiles:
        raise ValueError('Native global/local tile count disagrees with crop metadata')
    return tiles


def raw_sum(rgb, thermal):
    if not isinstance(rgb, torch.Tensor) or not isinstance(thermal, torch.Tensor):
        raise TypeError('Projected native features must be tensors')
    if rgb.ndim != 3 or rgb.shape != thermal.shape:
        raise ValueError('Projected native tile shape/order differs')
    if rgb.dtype != thermal.dtype or rgb.device != thermal.device or not rgb.is_floating_point():
        raise ValueError('Projected native tile dtype/device differs')
    return rgb + thermal


def native_assemble_projected(model, inputs, projected):
    """Run the EXACT native layout/scatter without re-encoding either image.

    A stateless proxy supplies already-projected features to the untouched native
    prepare_inputs_embeds function. It retains original newline/view embeddings
    and native text embedding lookup; no decoder or parameter is replaced.
    """
    proxy = SimpleNamespace(vision=lambda pixels: projected, projector=lambda features: features,
                            language=model.language, tile_tag=model.tile_tag,
                            global_view_pos=model.global_view_pos)
    for name in ('image_newline', 'view_seperator', 'tile_indicators'):
        if hasattr(model, name):
            setattr(proxy, name, getattr(model, name))
    return type(model).prepare_inputs_embeds(proxy, **inputs)


@contextmanager
def scoped_forward(module, replacement):
    had_override = 'forward' in module.__dict__
    prior = module.__dict__.get('forward')
    module.forward = replacement
    try:
        yield
    finally:
        if had_override:
            module.forward = prior
        else:
            delattr(module, 'forward')


@contextmanager
def paired_projector(model, rgb_inputs, thermal_inputs, state, debug_capture=None):
    tiles = validate_native_inputs(rgb_inputs, thermal_inputs)
    if model.tile_tag != '2D':
        raise ValueError('Expected current checkpoint native 2D tile tagging')
    thermal_features = model.vision(thermal_inputs.images[0, :tiles])
    state['thermal_vision_calls'] += 1
    thermal = model.projector(thermal_features)
    state['thermal_projector_calls'] += 1
    original = model.projector.forward

    def fused_forward(features):
        if state['rgb_projector_calls']:
            raise RuntimeError('Unexpected repeated RGB projector before generation')
        rgb = original(features)
        state['rgb_projector_calls'] += 1
        fused = raw_sum(rgb, thermal)
        if fused.shape[0] != tiles or fused.shape[-1] != int(model.config.projector_config.n_embed):
            raise ValueError('Native projected tile count/hidden dimension changed')
        state['fusion_calls'] += 1
        state['feature_shape'] = list(fused.shape)
        state['feature_dtype'] = str(fused.dtype)
        state['feature_device'] = str(fused.device)
        state['_fused'] = fused
        if debug_capture is not None:
            debug_capture('native_projector_output', rgb, thermal, fused)
        return fused

    with scoped_forward(model.projector, fused_forward):
        yield


class Runtime(DeepSeekVL2Runtime):
    def __init__(self, checkpoint, device, root=None):
        device = torch.device(device)
        if device.type != 'cuda' or device.index is None:
            raise ValueError('Explicit local CUDA device is required')
        torch.cuda.set_device(device)
        super().__init__(checkpoint, device)
        self.model.requires_grad_(False)
        self._call_lock = threading.Lock()
        self._parameter_signature = self._parameters()
        self.last_fusion_audit = None
        self.debug_capture = None
        self.loading = dict(model_class=type(self.model).__name__,
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            dtype=str(next(self.model.parameters()).dtype),
            strict_loading='current inherited loader raises every missing/unexpected/mismatched/error entry',
            rope_inv_freq_dtypes=sorted({str(layer.self_attn.rotary_emb.inv_freq.dtype) for layer in self.model.language.model.layers}),
            processor_class=type(self.processor).__name__,
            precision='native BF16 parameters; FP32 RoPE inv_freq; device-only transfer; unchanged historical SDPA shim',
            fusion='raw postprojector all-global/local-tile RGB+T before native separator/layout/scatter once',
            frozen_weights=True, no_new_learned_layers=True,
            output_selection='current native first VALID generated ref/det pair; integer coord/999 mapping; no union/GT choice')

    def _parameters(self):
        return tuple((n, id(p), tuple(p.shape), str(p.dtype), str(p.device), bool(p.requires_grad), p._version)
                     for n, p in self.model.named_parameters())

    def __call__(self, rgb, thermal, expression):
        validate_pair(rgb, thermal)
        conversation = conversation_for(expression)
        if not self._call_lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant DeepSeek RGB-T calls are unsupported')
        state = dict(thermal_vision_calls=0, thermal_projector_calls=0, rgb_projector_calls=0,
                     fusion_calls=0, native_assembly_checks=0, language_prefill_calls=0)
        self.last_fusion_audit = None
        handle = None
        try:
            torch.cuda.set_device(self.device)
            if self.model.training or self._parameters() != self._parameter_signature:
                raise RuntimeError('Frozen DeepSeek eval parameters changed')
            for layer in self.model.language.model.layers:
                if layer.self_attn.rotary_emb.inv_freq.dtype != torch.float32:
                    raise RuntimeError('Native RoPE inv_freq must remain FP32')
            inputs = [self.processor(conversations=conversation_for(expression), images=[frame],
                       force_batchify=True, system_prompt='').to(self.device)
                      for frame in (rgb, Image.fromarray(thermal, mode='RGB'))]
            validate_native_inputs(*inputs)
            torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            with torch.inference_mode():
                with paired_projector(self.model, inputs[0], inputs[1], state, self.debug_capture):
                    embeds = self.model.prepare_inputs_embeds(**inputs[0])
                expected = native_assemble_projected(self.model, inputs[0], state['_fused'])
                if not torch.equal(embeds, expected):
                    raise ValueError('Native visual layout/newline/separator/text embedding assembly changed')
                state['native_assembly_checks'] += 1
                state['native_image_slots'] = int(inputs[0].images_seq_mask.sum())
                state['spatial_crop'] = inputs[0].images_spatial_crop.detach().cpu().tolist()
                def consumer(module, args, kwargs):
                    actual = kwargs.get('inputs_embeds')
                    if actual is None or actual.shape[1] != embeds.shape[1]:
                        return
                    if state['language_prefill_calls']:
                        raise RuntimeError('Unexpected duplicate native language prefill')
                    if not torch.equal(actual, embeds):
                        raise ValueError('Actual native language input differs from paired visual assembly')
                    state['language_prefill_calls'] += 1
                handle = self.model.language.model.register_forward_pre_hook(consumer, with_kwargs=True)
                tokens = self.model.language.generate(inputs_embeds=embeds, attention_mask=inputs[0].attention_mask,
                    pad_token_id=self.tokenizer.eos_token_id, bos_token_id=self.tokenizer.bos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id, max_new_tokens=512, do_sample=False, use_cache=True)
            torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - start
            expected_counts = dict(thermal_vision_calls=1, thermal_projector_calls=1, rgb_projector_calls=1,
                                   fusion_calls=1, native_assembly_checks=1, language_prefill_calls=1)
            if any(state[k] != v for k, v in expected_counts.items()):
                raise RuntimeError(f'Unexpected DeepSeek paired fusion counts: {state}')
            if self._parameters() != self._parameter_signature:
                raise RuntimeError('Frozen DeepSeek parameters changed during generation')
            answer = self.tokenizer.decode(tokens[0].detach().cpu().tolist(), skip_special_tokens=False)
            self.last_fusion_audit = {k:v for k,v in state.items() if not k.startswith('_')}
            self.last_fusion_audit.update(operation='F_RGB + F_T',
                fusion_boundary='native projector output for all global/local tiles BEFORE native newline/view separator insertion and image masked_scatter',
                current_cuda_device=int(torch.cuda.current_device()), all_parameters_frozen=True,
                image_newline_and_view_separator='original native terms inserted ONCE; nonimage text embeddings unchanged')
            return dict(response=answer, raw_answer=answer, pred_xyxy=parse_grounded_box(answer, rgb.width, rgb.height, expression),
                query=conversation[0]['content'], prompt=conversation[0]['content'],
                rendered_chat_prompt=inputs[0].sft_format[0], original_size=[rgb.width, rgb.height],
                processor_tensor_shapes={k:list(inputs[0][k].shape) for k in inputs[0].keys() if torch.is_tensor(inputs[0][k])},
                thermal_processor_tensor_shapes={k:list(inputs[1][k].shape) for k in inputs[1].keys() if torch.is_tensor(inputs[1][k])},
                images_spatial_crop=inputs[0].images_spatial_crop.detach().cpu().tolist(),
                input_tokens=int(inputs[0].input_ids.shape[1]), output_tokens=int(tokens.shape[1]),
                generation_seconds=elapsed,
                process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        finally:
            if handle is not None:
                handle.remove()
            state.pop('_fused', None)
            self._call_lock.release()
