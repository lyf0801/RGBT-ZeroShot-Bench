"""Frozen CogCoM RGB-T raw sum at the native post-GLU visual boundary.

Project adapter, not an author-native RGB-T checkpoint. Native EVA490 and GLU
weights separately encode paired original RGB/repeat3 thermal; spatial outputs
are raw-added before the author's unchanged BOI/EOI insertion and SAT decoder.
The official chat loop, including model-requested image manipulation, remains
intact. The same native manipulation is mirrored on thermal at every turn.
"""
from contextlib import contextmanager
import os
import threading
import time

import numpy as np
from PIL import Image
import torch

from cogcom_runtime_zenith import Runtime as NativeRuntime, PROMPT, parse_boxes

FUSION_POLICY = 'cogcom-rgbt-eva490-post-glu-spatial-raw-sum-v1'


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('RGB must be original-size PIL RGB')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be stored uint8 first channel repeated3')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or min(thermal.shape[:2]) <= 0:
        raise ValueError('Thermal must be nonempty HWC3')
    if rgb.size != (thermal.shape[1], thermal.shape[0]):
        raise ValueError('RGB/T original geometry differs; no silent registration')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1])
            and np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('Thermal channels must be identical')


def raw_add(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError('Expected native projected tensor outputs')
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError('RGB/T visual feature shape/dtype/device differs')
    if a.ndim != 3 or not torch.is_floating_point(a):
        raise ValueError('Expected floating [B,N,D] projected spatial tokens')
    if tuple(a.shape) != (1, 1225, 4096):
        raise ValueError(f'Native CogCoM post-GLU dimensions changed: {list(a.shape)}')
    return a + b


def _restore(obj, name, existed, value):
    if existed:
        setattr(obj, name, value)
    else:
        delattr(obj, name)


@contextmanager
def singleton_sat_environment(device_index):
    """SAT reads distributed environment again, independently of native args.

    Each worker must load its own complete model, even under outer torchrun.
    LOCAL_RANK must stay the explicit logical GPU index, not singleton rank0.
    Existing initialized multi-rank groups cannot safely be converted here.
    """
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise RuntimeError('Load CogCoM full replicas before initializing any outer multi-rank process group')
    names = ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT')
    old = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update(RANK='0', WORLD_SIZE='1', LOCAL_RANK=str(device_index), LOCAL_WORLD_SIZE='1')
        os.environ.pop('MASTER_ADDR', None)
        os.environ.pop('MASTER_PORT', None)
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def paired_projected_features(eva, get_thermal_inputs, state, debug_capture=None):
    """Override only this instance's GLU forward, with finally restoration.

    Native ImageMixin already produced RGB EVA tokens. Compute its GLU result,
    then use the exact same EVA and GLU for thermal. Return raw spatial sum.
    The caller's native word_embedding_forward adds BOI/EOI exactly once.
    """
    projector = eva.linear_proj
    original = projector.forward
    existed, previous = 'forward' in projector.__dict__, projector.__dict__.get('forward')

    def project(rgb_eva):
        turn = state['turns'][-1] if state['turns'] else None
        if turn is None or turn['fusion_calls']:
            raise RuntimeError('Native vision call lacks a fresh paired processor turn')
        thermal_inputs = get_thermal_inputs()
        if not thermal_inputs:
            raise RuntimeError('Thermal native processor output is missing')
        rgb_features = original(rgb_eva)
        state['rgb_projector_calls'] += 1
        thermal_eva = eva.vit_model(**thermal_inputs)[0]
        state['thermal_encoder_calls'] += 1
        thermal_features = original(thermal_eva)
        state['thermal_projector_calls'] += 1
        summed = raw_add(rgb_features, thermal_features)
        state['fusion_calls'] += 1
        turn.update(fusion_calls=1, feature_shape=list(summed.shape), feature_dtype=str(summed.dtype))
        if debug_capture is not None:
            debug_capture('vision490', rgb_features, thermal_features, summed)
        return summed

    projector.forward = project
    try:
        yield
    finally:
        _restore(projector, 'forward', existed, previous)


class Runtime(NativeRuntime):
    """Unchanged strict native SAT loader/chat with paired projected visuals."""
    def __init__(self, checkpoint, device, root):
        target = torch.device(device)
        if target.type != 'cuda' or target.index is None:
            raise ValueError('Use explicit logical CUDA device cuda:N')
        if torch.cuda.current_device() != target.index:
            raise RuntimeError('Evaluator must bind torch.cuda.set_device before runtime loading')
        with singleton_sat_environment(target.index):
            super().__init__(checkpoint, device, root)
        from sat.mpu import get_model_parallel_world_size
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() != 1:
            raise RuntimeError('Native SAT must retain an isolated singleton process group per full model replica')
        if get_model_parallel_world_size() != 1:
            raise RuntimeError('Native SAT model parallel size must stay1')
        if torch.cuda.current_device() != target.index:
            raise RuntimeError('SAT loader changed the explicit current CUDA device')
        if any(p.device != target or p.dtype != torch.bfloat16 for p in self.model.parameters()):
            raise RuntimeError('Every official parameter must stay BF16 on the requested GPU')
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('RGB-T requires all checkpoint parameters frozen')
        if self.model.image_length != 1225 or self.cross_image_processor is not None:
            raise RuntimeError('This adapter requires official CogCoM one490 visual branch/image_length1225')
        self._lock = threading.Lock()
        self.last_fusion_audit = {}
        self.debug_capture = None
        self.loading.update(fusion_policy=FUSION_POLICY, frozen=True,
            fusion='raw post-GLU spatial RGB+T before native BOI/EOI and language decoder',
            visual_special_tokens='native BOI/EOI concatenated once after spatial raw sum',
            current_cuda_device=torch.cuda.current_device(), sat_world_size=1,
            trainable_parameters=0, paired_manipulation='unchanged native process_response mirrored on thermal')

    def __call__(self, rgb, thermal_repeated, expression):
        validate_pair(rgb, thermal_repeated)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('CogCoM RGB-T runtime is not reentrant')
        state = dict(fusion_policy=FUSION_POLICY, device=str(self.device),
            cuda_current_device=torch.cuda.current_device(), sat_world_size=torch.distributed.get_world_size(),
            rgb_projector_calls=0, thermal_encoder_calls=0, thermal_projector_calls=0,
            fusion_calls=0, vision_module_calls=0, language_prefill_calls=0,
            language_forward_calls=0, response_processor_calls=0, turns=[])
        self.last_fusion_audit = state
        handles = []
        text = self.text_processor
        existed, previous = 'process_response' in text.__dict__, text.__dict__.get('process_response')
        original_response = text.process_response
        response_overridden = False
        current_thermal = Image.fromarray(thermal_repeated, mode='RGB')
        thermal_inputs = {}
        try:
            if torch.cuda.current_device() != self.device.index:
                raise RuntimeError('Current CUDA device changed after CogCoM loading')
            query = PROMPT.format(phrase=expression)
            prompt = text.history_to_prompt(history=None, query=query)
            context_tokens = text(prompt)['input_ids'].shape[-1]
            common = dict(prompt=query, query=query, original_size=list(rgb.size),
                vision_size=[490, 490], context_tokens=context_tokens)
            if context_tokens >= 2048:
                state['skipped_context_limit'] = True
                return dict(response='', raw_answer='', official_history=[], vision_calls=[],
                    pred_xyxy=None, candidate_boxes=[], normalized_boxes=[],
                    invalid_reason='official 2048 total-token context exceeded; no silent truncation', **common)
            eva = self.model.get_mixin('eva')

            def record_processor(frame):
                nonlocal thermal_inputs
                if frame.size != current_thermal.size:
                    raise RuntimeError('Native RGB manipulation and mirrored thermal geometry differ')
                rgb_processed = self.image_processor(frame)
                thermal_processed = self.image_processor(current_thermal)
                if set(rgb_processed) != set(thermal_processed):
                    raise RuntimeError('Native RGB/T processor metadata keys differ')
                thermal_inputs = {}
                for key, value in thermal_processed.items():
                    reference = rgb_processed[key]
                    if key != 'image':
                        if isinstance(value, torch.Tensor):
                            if not isinstance(reference, torch.Tensor) or not torch.equal(value, reference):
                                raise RuntimeError(f'Native RGB/T processor metadata differs: {key}')
                        elif value != reference:
                            raise RuntimeError(f'Native RGB/T processor metadata differs: {key}')
                    if isinstance(value, torch.Tensor):
                        if value.dtype not in (torch.int, torch.long):
                            value = value.to(torch.bfloat16)
                        value = value.to(self.device)
                    thermal_inputs[key] = value
                if list(rgb_processed['image'].shape) != [1, 3, 490, 490]:
                    raise RuntimeError('Native CogCoM490 preprocessing changed')
                state['turns'].append(dict(source_size=list(frame.size),
                    tensor_shape=list(rgb_processed['image'].shape), fusion_calls=0))
                return rgb_processed

            def paired_response(response, frame):
                nonlocal current_thermal
                if frame.size != current_thermal.size:
                    raise RuntimeError('Native response frame differs from paired thermal geometry')
                native = original_response(response, frame)
                mirrored = original_response(response, current_thermal)
                if (native[0], native[1], native[3]) != (mirrored[0], mirrored[1], mirrored[3]):
                    raise RuntimeError('Native RGB/T manipulation control flow differs')
                if native[2].size != mirrored[2].size:
                    raise RuntimeError('Native RGB/T manipulation output sizes differ')
                current_thermal = mirrored[2]
                state['response_processor_calls'] += 1
                state['turns'][-1]['next_source_size'] = list(current_thermal.size)
                state['turns'][-1]['done'] = bool(native[3])
                return native

            def vision_hook(module, args):
                state['vision_module_calls'] += 1

            def language_hook(module, args, kwargs):
                state['language_forward_calls'] += 1
                ids = kwargs.get('input_ids', args[0] if args else None)
                if ids is not None and ids.shape[-1] > 1:
                    state['language_prefill_calls'] += 1

            handles.append(eva.vit_model.register_forward_pre_hook(vision_hook))
            handles.append(self.model.register_forward_pre_hook(language_hook, with_kwargs=True))
            text.process_response = paired_response
            response_overridden = True
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            with torch.no_grad(), paired_projected_features(eva, lambda: thermal_inputs, state, self.debug_capture):
                response, history, cached_image = self.chat('', self.model, text,
                    record_processor, self.cross_image_processor, query, history=None, image=rgb,
                    max_length=2048, top_p=0.4, top_k=1, temperature=0.8, repetition_penalty=1.2,
                    invalid_slices=text.invalid_slices, no_prompt=False, add_preprompt=False, parse_result=False)
            torch.cuda.synchronize(self.device)
            seconds = time.perf_counter() - started
            turns = len(state['turns'])
            expected = dict(rgb_projector_calls=turns, thermal_encoder_calls=turns,
                thermal_projector_calls=turns, fusion_calls=turns, vision_module_calls=2*turns,
                language_prefill_calls=turns, response_processor_calls=turns)
            if turns < 1 or any(state[k] != value for k, value in expected.items()):
                raise RuntimeError(f'Native paired execution counts differ: {state}')
            return dict(response=response, raw_answer=response, official_history=history,
                vision_calls=[dict(source_size=t['source_size'], tensor_shape=t['tensor_shape'])
                              for t in state['turns']],
                generation_seconds=seconds,
                process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                **common, **parse_boxes(response, rgb.width, rgb.height))
        finally:
            if response_overridden:
                _restore(text, 'process_response', existed, previous)
            for handle in handles:
                handle.remove()
            self._lock.release()
