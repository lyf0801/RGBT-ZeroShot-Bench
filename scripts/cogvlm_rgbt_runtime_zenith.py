"""Frozen CogVLM grounding RGB-T adapter; never modifies single-modal sources.

The checkpoint's native EVA2CLIPModel.forward remains the visual entry. The
scoped GLU override adds its RGB spatial tokens to the same GLU's thermal
tokens, before the outer native forward inserts BOI/EOI once. Both branches
include their checkpoint positional embeddings. This is a benchmark RGB-T
feature-sum adaptation, not an author-provided RGB-T architecture.
"""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import re
import threading

from cogvlm_groma_runtime import COGVLM_PROMPT, CogVLM as NativeCogVLM, ROOT as NATIVE_ROOT


PROMPT = COGVLM_PROMPT
SPATIAL_SHAPE = (1, 1225, 4096)
VISION_SHAPE = (1, 1227, 4096)
PIXEL_SHAPE = (3, 490, 490)
NATIVE_FINGERPRINTS = {
    'scripts/cogvlm_groma_runtime.py': 'd47b53d38d6d5e6f46d312b2c79d3d79a4f454223b953b2079a50650795cdb84',
    'checkpoints/cogvlm-grounding-generalist/visual.py': 'd8ba367c364ccf3fda6d5c15b177b593c6375f034c432ac4cd5d339e225c39a0',
    'checkpoints/cogvlm-grounding-generalist/modeling_cogvlm.py': 'a7fb0454df1801bd6a925795253ad24df87b3b9eeeec39c35202edd8b6137e93',
    'checkpoints/cogvlm-grounding-generalist/configuration_cogvlm.py': 'a30b92835cb79a57ec6b4fa2c533993056ca0ac71053575e635ed64393eba3d9',
    'checkpoints/cogvlm-grounding-generalist/config.json': 'ccad38e89269ba5b1f9bc1e4a9a7f8437523d2d61a54569b30aa57a09aca98f4',
}
BOX_PATTERN = r'\[\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\]?'


def verify_native_sources(root):
    root = Path(root).resolve()
    actual = {}
    for relative, expected in NATIVE_FINGERPRINTS.items():
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f'CogVLM native source changed; audit before reuse: {relative}')
        actual[relative] = digest
    return actual


def validate_pair(rgb, thermal):
    """Require original RGB PIL pixels and repeated uint8 first-channel T."""
    import numpy as np
    from PIL import Image
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('RGB must be an original RGB-mode PIL image')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be an HWC uint8 numpy array')
    if thermal.ndim != 3 or thermal.shape[2] != 3:
        raise ValueError('Thermal requires exactly three repeated channels')
    if rgb.width <= 0 or rgb.height <= 0 or thermal.shape[:2] != (rgb.height, rgb.width):
        raise ValueError('RGB and thermal original geometry must match and be nonempty')
    if not (np.array_equal(thermal[:, :, 0], thermal[:, :, 1]) and
            np.array_equal(thermal[:, :, 0], thermal[:, :, 2])):
        raise ValueError('Thermal must repeat the stored uint8 first channel, not pseudocolor')


def parse_boxes(response, width, height):
    """Exact aligned native integer parser/clamp, then first-box validity.

    This intentionally retains native syntactic matching (not a new JSON or
    float parser). A later valid box never replaces a degenerate first match.
    The single-target first-box reduction is the existing benchmark policy.
    """
    fields = [list(map(int, values)) for values in re.findall(BOX_PATTERN, response)]
    candidates = [[max(0., min(float(width if i % 2 == 0 else height),
                              value * (width if i % 2 == 0 else height) / 1000))
                   for i, value in enumerate(box)] for box in fields]
    prediction = candidates[0] if candidates else None
    result = dict(normalized_boxes=fields, candidate_boxes=candidates,
                  pred_xyxy=prediction, parse_error=None,
                  invalid_reason=None if prediction is not None else 'no_native_integer_box')
    if prediction is not None and (len(prediction) != 4 or
            not all(math.isfinite(float(value)) for value in prediction) or
            prediction[2] <= prediction[0] or prediction[3] <= prediction[1]):
        result.update(raw_invalid_pred_xyxy=prediction, pred_xyxy=None,
                      parse_error='nonfinite_or_degenerate_first_box',
                      invalid_reason='nonfinite_or_degenerate_first_box')
    return result


def raw_add(rgb, thermal):
    import torch
    if tuple(rgb.shape) != SPATIAL_SHAPE or tuple(thermal.shape) != SPATIAL_SHAPE:
        raise ValueError(f'Expected post-GLU spatial shapes {SPATIAL_SHAPE}: {rgb.shape}, {thermal.shape}')
    if rgb.dtype != thermal.dtype or rgb.device != thermal.device or not torch.is_floating_point(rgb):
        raise ValueError('Raw sum requires identical floating dtype and device')
    return rgb + thermal


@contextmanager
def scoped_method(owner, name, replacement):
    """Restore the exact prior instance/class method even on exceptions."""
    sentinel = object()
    existing = owner.__dict__.get(name, sentinel)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if existing is sentinel:
            delattr(owner, name)
        else:
            setattr(owner, name, existing)


@contextmanager
def paired_projected_features(vision, thermal_pixels, state, debug_capture=None):
    """Use the unchanged native vision forward twice; add after its GLU.

    The guarded nested thermal forward computes native BOI/EOI for normal
    execution, but they are discarded. Only the RGB outer forward's native
    BOI/EOI are inserted into the single language input. Native positional
    embedding effects remain in both spatial branches before the raw sum.
    """
    import torch
    projector = vision.linear_proj
    original = projector.forward
    in_thermal = False

    def project(value):
        nonlocal in_thermal
        if in_thermal:
            state['thermal_projector_calls'] += 1
            return original(value)
        if state['fusion_calls'] or state['rgb_projector_calls']:
            raise RuntimeError('Unexpected additional CogVLM visual prefill/projector call')
        state['rgb_projector_calls'] += 1
        rgb_features = original(value)
        if tuple(rgb_features.shape) != SPATIAL_SHAPE:
            raise ValueError(f'Unexpected RGB post-GLU shape: {rgb_features.shape}')
        in_thermal = True
        try:
            state['thermal_encoder_calls'] += 1
            thermal_complete = vision(thermal_pixels)
        finally:
            in_thermal = False
        if tuple(thermal_complete.shape) != VISION_SHAPE:
            raise ValueError(f'Unexpected thermal native vision shape: {thermal_complete.shape}')
        if not (torch.equal(thermal_complete[:, :1], vision.boi) and
                torch.equal(thermal_complete[:, -1:], vision.eoi)):
            raise ValueError('Thermal native BOI/EOI assembly changed')
        thermal_features = thermal_complete[:, 1:-1]
        summed = raw_add(rgb_features, thermal_features)
        state['fusion_calls'] += 1
        state['spatial_sum'] = summed
        state['feature_shape'] = list(summed.shape)
        state['feature_dtype'] = str(summed.dtype)
        state['feature_device'] = str(summed.device)
        if debug_capture is not None:
            debug_capture('vision490', rgb_features, thermal_features, summed)
        return summed

    with scoped_method(projector, 'forward', project):
        yield


def _require_current_device(device):
    import torch
    if device.type != 'cuda' or device.index is None:
        raise ValueError('CogVLM RGB-T requires an explicit cuda:N device')
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f'Current CUDA device does not match bound runtime {device}')


class Runtime(NativeCogVLM):
    def __init__(self, checkpoint, device, root):
        import torch
        root = Path(root).resolve()
        checkpoint = Path(checkpoint).resolve()
        if root != NATIVE_ROOT.resolve() or checkpoint != (root / 'checkpoints/cogvlm-grounding-generalist').resolve():
            raise ValueError('Checkpoint/root must match the current canonical native CogVLM adapter')
        source_fingerprints = verify_native_sources(root)
        bound = torch.device(device)
        if bound.type != 'cuda' or bound.index is None:
            raise ValueError('CogVLM RGB-T requires an explicit cuda:N device')
        # Native xformers/custom CUDA code must start on this replica's device.
        torch.cuda.set_device(bound)
        _require_current_device(bound)
        super().__init__(str(bound))
        _require_current_device(self.device)
        parameters = list(self.model.parameters())
        if any(p.is_meta or p.requires_grad or p.dtype != torch.bfloat16 or p.device != self.device for p in parameters):
            raise ValueError('CogVLM must be fully loaded, frozen BF16 on the bound device')
        if self.model.training or self.model.config.vision_config['patch_size'] != 14:
            raise ValueError('Unexpected native CogVLM training state or patch size')
        self._lock = threading.Lock()
        self.debug_capture = None
        self.last_fusion_audit = {}
        self.loading.update(native_source_sha256=source_fingerprints,
                            rgbt_adaptation='same frozen native vision; post-GLU spatial RGB+T; native BOI/EOI once',
                            bound_device=str(self.device), all_parameters_frozen=True)

    def __call__(self, rgb, thermal, expression):
        import torch
        from PIL import Image
        validate_pair(rgb, thermal)
        _require_current_device(self.device)
        if not isinstance(expression, str):
            raise TypeError('The referring expression must be the original string')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent calls cannot share a scoped CogVLM runtime')
        state = dict(rgb_projector_calls=0, thermal_projector_calls=0,
                     thermal_encoder_calls=0, fusion_calls=0, vision_module_calls=0,
                     language_prefill_calls=0, native_assembly_checks=0)
        self.last_fusion_audit = {}
        vision = self.model.model.vision
        language = self.model.model
        handle = None
        original_llm_forward = language.llm_forward
        try:
            query = PROMPT.format(expression=expression)
            conversations = [self.model.build_conversation_input_ids(
                self.tokenizer, query=query, history=[], images=[frame], template_version='base')
                for frame in (rgb, Image.fromarray(thermal, mode='RGB'))]
            for name in ('input_ids', 'token_type_ids', 'attention_mask'):
                if not torch.equal(conversations[0][name], conversations[1][name]):
                    raise ValueError(f'RGB/T native text conversation differs: {name}')
            if any(len(conversation['images']) != 1 for conversation in conversations):
                raise ValueError('Native CogVLM requires one image for each separate encoding')
            pixels = [conversation['images'][0].to(self.device).to(torch.bfloat16)
                      for conversation in conversations]
            if any(tuple(value.shape) != PIXEL_SHAPE for value in pixels):
                raise ValueError(f'Unexpected official CogVLM image shapes: {[tuple(p.shape) for p in pixels]}')
            inputs = {name: conversations[0][name].unsqueeze(0).to(self.device)
                      for name in ('input_ids', 'token_type_ids', 'attention_mask')}
            inputs['images'] = [[pixels[0]]]
            if int((inputs['token_type_ids'] == 1).sum()) != VISION_SHAPE[1]:
                raise ValueError('Native CogVLM visual token slots changed')

            def count_vision(*unused):
                state['vision_module_calls'] += 1

            def llm_forward(*args, **kwargs):
                # Native forward supplies keywords; cached decode has no embeds.
                if kwargs.get('past_key_values') is None and kwargs.get('inputs_embeds') is not None:
                    if state['language_prefill_calls']:
                        raise RuntimeError('Unexpected repeated language prefill')
                    state['language_prefill_calls'] += 1
                    expected = torch.cat((vision.boi, state['spatial_sum'], vision.eoi), dim=1)
                    actual = kwargs['inputs_embeds'][kwargs['token_type_ids'] == 1]
                    if not torch.equal(actual, expected.reshape(-1, expected.shape[-1])):
                        raise ValueError('Language visual slots differ from BOI + raw spatial sum + EOI')
                    state['native_assembly_checks'] += 1
                return original_llm_forward(*args, **kwargs)

            handle = vision.register_forward_pre_hook(count_vision)
            with torch.inference_mode(), scoped_method(language, 'llm_forward', llm_forward), \
                    paired_projected_features(vision, pixels[1].unsqueeze(0), state, self.debug_capture):
                ids = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
            expected_counts = dict(rgb_projector_calls=1, thermal_projector_calls=1,
                                   thermal_encoder_calls=1, fusion_calls=1, vision_module_calls=2,
                                   language_prefill_calls=1, native_assembly_checks=1)
            if any(state[key] != count for key, count in expected_counts.items()):
                raise RuntimeError(f'Unexpected CogVLM fusion call counts: {state}')
            response = self.tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
            self.last_fusion_audit = {key: value for key, value in state.items() if key != 'spatial_sum'}
            self.last_fusion_audit.update(
                operation='F_RGB + F_T', fusion_boundary='native vision.linear_proj output, before native BOI/EOI',
                native_position_embeddings='encoded separately in both branches; both contributions retained in raw sum',
                boi_eoi='native outer vision inserts once; nested thermal copies discarded',
                native_template='base', source_size=list(rgb.size),
                rgb_processor_shape=list(pixels[0].shape), thermal_processor_shape=list(pixels[1].shape),
                current_cuda_device=int(torch.cuda.current_device()), all_parameters_frozen=True)
            result = parse_boxes(response, rgb.width, rgb.height)
            result.update(prompt=query, query=query, response=response, raw_answer=response,
                          processor_image_shape=list(pixels[0].shape),
                          input_tokens=int(inputs['input_ids'].shape[1]))
            return result
        finally:
            if handle is not None:
                handle.remove()
            self._lock.release()
