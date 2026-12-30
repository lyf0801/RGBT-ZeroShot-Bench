"""Frozen ChatRex RGB-T raw sums at native proposal/global/ROI feature boundaries.

Project RGB-T adaptation, not an author-native RGB-T model. UPN's projected
multiscale visual sequence is summed before its original transformer. ChatRex's
native CLIP+ConvNeXt global and ROI projected tokens are independently summed
before the original single-image language prefill. No averaging or new layers.
"""
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

from chatrex_protocol import build_prompt
from chatrex_runtime import load_upn

FUSION_POLICY = 'chatrex-rgbt-upn-src-global-roi-raw-sum-v1'


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('RGB must be original-size PIL RGB')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be stored uint8 first-channel repeated3')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or min(thermal.shape[:2]) <= 0:
        raise ValueError('Thermal must be nonempty HWC3')
    if (thermal.shape[1], thermal.shape[0]) != rgb.size:
        raise ValueError('RGB/T geometry differs; no silent alignment or resize')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1])
            and np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('Thermal channels must be identical')


def raw_add(a, b, name):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError(f'{name}: expected dense tensors')
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError(f'{name}: feature shape/dtype/device mismatch')
    if a.ndim < 2 or not torch.is_floating_point(a):
        raise ValueError(f'{name}: expected dense floating visual features')
    return a + b


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _identity(path):
    path = Path(path)
    stat = path.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _source_fingerprint():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _restore_override(obj, name, had, previous):
    if had:
        setattr(obj, name, previous)
    else:
        delattr(obj, name)


@contextmanager
def paired_upn_features(model, thermal_samples, state, debug_capture=None):
    """Native feature projection twice; positional/mask metadata exactly once."""
    original = model.forward_backbone_encoder
    had = 'forward_backbone_encoder' in model.__dict__
    previous = model.__dict__.get('forward_backbone_encoder')
    thermal = original(thermal_samples)
    state['thermal_upn_encoder_calls'] += 1
    if not isinstance(thermal, tuple) or len(thermal) != 6:
        raise ValueError('Expected official six-field UPN feature interface')

    def encode(rgb_samples):
        if state['rgb_upn_encoder_calls']:
            raise RuntimeError('Unexpected repeated UPN backbone call')
        rgb = original(rgb_samples)
        state['rgb_upn_encoder_calls'] += 1
        if not isinstance(rgb, tuple) or len(rgb) != 6:
            raise ValueError('Unexpected UPN feature interface')
        for i in range(1, 6):
            if (not isinstance(rgb[i], torch.Tensor) or not isinstance(thermal[i], torch.Tensor)
                    or rgb[i].shape != thermal[i].shape
                    or rgb[i].dtype != thermal[i].dtype
                    or rgb[i].device != thermal[i].device
                    or not torch.equal(rgb[i], thermal[i])):
                raise ValueError(f'UPN position/mask/geometry metadata differs at field {i}')
        fused = raw_add(rgb[0], thermal[0], 'UPN src_flatten')
        state['upn_fusion_calls'] += 1
        state['upn_feature_shape'] = list(fused.shape)
        state['upn_feature_dtype'] = str(fused.dtype)
        state['upn_metadata_equal'] = True
        if debug_capture is not None:
            debug_capture('upn_src_flatten', rgb[0], thermal[0], fused)
        return (fused, *rgb[1:])

    model.forward_backbone_encoder = encode
    try:
        yield
    finally:
        _restore_override(model, 'forward_backbone_encoder', had, previous)


def _clone_inputs(inputs, device):
    return {key: value.detach().clone().to(device) for key, value in inputs.items()}


@contextmanager
def paired_chatrex_tokens(model, thermal_inputs, state, debug_capture=None):
    """Capture native thermal tokens; sum both native RGB token families once.

    The original thermal preparation calls the shared CLIP, ConvNeXt, native
    fuser/projector, ROI encoder/projector and text embedding lookup, but never
    a language transformer forward. Original RGB generate does the only LLM
    prefill/decode. Independent cloned boxes avoid native ROI in-place mutation.
    """
    captured = {}
    handles = []
    modules = {'global': model.projector, 'roi': model.vp_projector}

    def capture(name):
        def hook(module, args, output):
            if name in captured:
                raise RuntimeError(f'Repeated thermal {name} projection')
            if not isinstance(output, torch.Tensor):
                raise TypeError(f'Expected native {name} tensor')
            captured[name] = output
            state[f'thermal_{name}_projector_calls'] += 1
        return hook

    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(capture(name)))
        prepared = model._prepare_data_for_llm(thermal_inputs)
        del prepared
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != set(modules):
        raise RuntimeError('Thermal preparation must produce global AND ROI tokens')

    def fuse(name):
        def hook(module, args, output):
            if state[f'rgb_{name}_projector_calls']:
                raise RuntimeError(f'Repeated RGB {name} projection')
            state[f'rgb_{name}_projector_calls'] += 1
            fused = raw_add(output, captured[name], f'ChatRex {name} tokens')
            state[f'{name}_fusion_calls'] += 1
            state[f'{name}_feature_shape'] = list(fused.shape)
            state[f'{name}_feature_dtype'] = str(fused.dtype)
            if debug_capture is not None:
                debug_capture(f'chatrex_{name}', output, captured[name], fused)
            return fused
        return hook

    handles = []
    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(fuse(name)))
        yield
    finally:
        for handle in handles:
            handle.remove()


class Runtime:
    """Same frozen official UPN and ChatRex weights, paired raw-sum inference."""
    def __init__(self, checkpoint, output, device):
        self.device = torch.device(device)
        if self.device.type != 'cuda' or self.device.index is None:
            raise ValueError('Use explicit bound logical CUDA device cuda:N')
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError('Caller must torch.cuda.set_device(device) before loading UPN')
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.upn = load_upn(str(self.device))
        self.upn.model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(checkpoint,
            trust_remote_code=True, local_files_only=True)
        self.model, loading = AutoModelForCausalLM.from_pretrained(checkpoint,
            trust_remote_code=True, use_safetensors=True, local_files_only=True,
            output_loading_info=True)
        if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys',
                                      'mismatched_keys', 'error_msgs')):
            raise RuntimeError(f'ChatRex checkpoint mismatch: {loading}')
        if any(p.is_meta for p in self.model.parameters()):
            raise RuntimeError('Unresolved ChatRex meta parameter')
        self.model.eval().requires_grad_(False).to(self.device)
        if next(self.model.parameters()).dtype != torch.float32:
            raise ValueError('Native ChatRex checkpoint weights must remain FP32')
        if next(self.upn.model.parameters()).dtype != torch.float32:
            raise ValueError('Native UPN must remain FP32')
        tok = self.processor.tokenizer
        self.generation = GenerationConfig(max_new_tokens=512, do_sample=False,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        self.last_fusion_audit = {}
        self.debug_capture = None
        self._lock = threading.Lock()
        self._source_sha256 = _source_fingerprint()
        _atomic_json(self.output/'model_runtime.json', dict(
            fusion_policy=FUSION_POLICY, device=str(self.device),
            cuda_current_device=torch.cuda.current_device(),
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            upn_parameter_count=sum(p.numel() for p in self.upn.model.parameters()),
            weight_dtype=str(next(self.model.parameters()).dtype),
            upn_weight_dtype=str(next(self.upn.model.parameters()).dtype),
            inference_autocast='bfloat16 for ChatRex only; UPN FP32',
            loading_info=loading, generation_config=self.generation.to_dict(),
            image_processor=self.processor.image_processor.to_dict(),
            single_box_mapping='first literal chosen tag in complete objects region; no union',
            roi_position_policy='native per-modality positional terms included before raw token sum',
            source_sha256=self._source_sha256))

    def _new_state(self):
        return {key: 0 for key in (
            'thermal_upn_encoder_calls', 'rgb_upn_encoder_calls', 'upn_fusion_calls',
            'thermal_global_projector_calls', 'rgb_global_projector_calls',
            'thermal_roi_projector_calls', 'rgb_roi_projector_calls',
            'global_fusion_calls', 'roi_fusion_calls', 'clip_encoder_calls',
            'convnext_encoder_calls', 'upn_transformer_calls', 'language_prefill_calls', 'language_forward_calls')}

    def proposals(self, rgb, thermal, filename, source_path, thermal_source_path, state):
        identity = dict(filename=str(filename), width=rgb.width, height=rgb.height,
            rgb_source=_identity(source_path), thermal_source=_identity(thermal_source_path),
            rgb_pixel_sha256=hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest(),
            thermal_pixel_sha256=hashlib.sha256(np.asarray(thermal).tobytes()).hexdigest(),
            fusion_policy=FUSION_POLICY, runtime_sha256=self._source_sha256)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = self.output/'proposal_cache'/f'{key}.json'
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved.get('identity') != identity:
                raise ValueError('Paired UPN proposal cache identity mismatch')
            state['upn_cache_hit'] = True
            state['upn_feature_audit'] = saved['fusion_audit']
            return saved['boxes'], saved['scores']
        from chatrex.upn.models.module import nested_tensor_from_tensor_list
        thermal_inputs, thermal_sizes = self.upn.construct_input([thermal])
        rgb_inputs, rgb_sizes = self.upn.construct_input([rgb])
        if rgb_sizes != thermal_sizes or any(a.shape != b.shape for a, b in zip(rgb_inputs, thermal_inputs)):
            raise ValueError('Native UPN RGB/T processed geometry differs')
        rgb_samples = nested_tensor_from_tensor_list(rgb_inputs).to(self.device)
        thermal_samples = nested_tensor_from_tensor_list(thermal_inputs).to(self.device)
        with torch.inference_mode(), paired_upn_features(self.upn.model, thermal_samples, state, self.debug_capture):
            outputs = self.upn.model(rgb_samples, 'fine_grained_prompt')
            native = self.upn.postprocess(outputs, rgb_sizes)
            filtered = self.upn.filter(native, min_score=.3, nms_value=.8)
        boxes = filtered['original_xyxy_boxes'][0] if filtered['original_xyxy_boxes'] else []
        scores = [float(s) for s in filtered['scores'][0]] if filtered['scores'] else []
        for key in ('thermal_upn_encoder_calls', 'rgb_upn_encoder_calls', 'upn_fusion_calls', 'upn_transformer_calls'):
            if state[key] != 1:
                raise RuntimeError(f'Expected exactly one {key}, got {state[key]}')
        audit = {key: value for key, value in state.items() if key.startswith('upn_') or key.endswith('_upn_encoder_calls')}
        _atomic_json(cache, dict(identity=identity, boxes=boxes, scores=scores, fusion_audit=audit))
        state['upn_cache_hit'] = False
        return boxes, scores

    def __call__(self, rgb, thermal_repeated, filename, expression, source_path, thermal_source_path):
        validate_pair(rgb, thermal_repeated)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('ChatRex RGB-T runtime cannot be used reentrantly')
        state = self._new_state()
        self.last_fusion_audit = state
        state.update(fusion_policy=FUSION_POLICY, device=str(self.device),
                     cuda_current_device=torch.cuda.current_device())
        handles = []

        def count(key):
            def hook(module, args):
                state[key] += 1
            return hook

        try:
            if torch.cuda.current_device() != self.device.index:
                raise RuntimeError('CUDA current device changed after runtime initialization')
            thermal = Image.fromarray(thermal_repeated, mode='RGB')
            handles.append(self.upn.model.transformer.register_forward_pre_hook(count('upn_transformer_calls')))
            boxes, scores = self.proposals(rgb, thermal, filename, source_path, thermal_source_path, state)
            prompt = build_prompt(expression)
            if not boxes:
                state['skipped_no_proposals'] = True
                return dict(response='', candidate_boxes=[], candidate_scores=[],
                    input_shapes={}, skip_reason='No fused UPN proposal above official threshold', prompt=prompt)
            rgb_inputs = self.processor.process(image=rgb, question=prompt, bbox=boxes)
            thermal_inputs = self.processor.process(image=thermal, question=prompt, bbox=boxes)
            if set(rgb_inputs) != set(thermal_inputs):
                raise ValueError('Native paired ChatRex input keys differ')
            for key in rgb_inputs:
                if rgb_inputs[key].shape != thermal_inputs[key].shape:
                    raise ValueError(f'Native paired ChatRex {key} shapes differ')
                if key not in ('pixel_values', 'pixel_values_aux') and not torch.equal(rgb_inputs[key], thermal_inputs[key]):
                    raise ValueError(f'Native paired ChatRex {key} metadata differs')
            state['same_proposals_and_text'] = True
            shapes = {key: list(value.shape) for key, value in rgb_inputs.items()}
            rgb_inputs = _clone_inputs(rgb_inputs, self.device)
            thermal_inputs = _clone_inputs(thermal_inputs, self.device)
            for module, key in ((self.model.vision_encoder, 'clip_encoder_calls'),
                                (self.model.vision_encoder_aux, 'convnext_encoder_calls')):
                handles.append(module.register_forward_pre_hook(count(key)))
            def language_hook(module, args, kwargs):
                state['language_forward_calls'] += 1
                if kwargs.get('inputs_embeds') is not None:
                    state['language_prefill_calls'] += 1
            handles.append(self.model.llm.register_forward_pre_hook(language_hook, with_kwargs=True))
            with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16), redirect_stdout(io.StringIO()):
                with paired_chatrex_tokens(self.model, thermal_inputs, state, self.debug_capture):
                    response = self.model.generate(rgb_inputs, gen_config=self.generation, tokenizer=self.processor.tokenizer)
            expected = dict(clip_encoder_calls=2, convnext_encoder_calls=2,
                thermal_global_projector_calls=1, rgb_global_projector_calls=1,
                thermal_roi_projector_calls=1, rgb_roi_projector_calls=1,
                global_fusion_calls=1, roi_fusion_calls=1)
            for key, value in expected.items():
                if state[key] != value:
                    raise RuntimeError(f'Native paired call count {key}: expected {value}, got {state[key]}')
            if state['language_prefill_calls'] != 1:
                raise RuntimeError('Expected exactly one native language embedding prefill')
            return dict(response=response, candidate_boxes=boxes, candidate_scores=scores,
                        input_shapes=shapes, skip_reason=None, prompt=prompt)
        finally:
            for handle in handles:
                handle.remove()
            self._lock.release()
