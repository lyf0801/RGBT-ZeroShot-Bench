"""Frozen native Gemma4 E4B visual A+B before multimodal embedding scatter.

Reuse the current (not retired REC-aligned) Gemma native runtime constructor,
task, generation configuration, sampled per-expression seed and first box rule.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import os
import threading
import time

import numpy as np
from PIL import Image
import torch
from gemma4_runtime_zenith import Runtime as NativeRuntime, PROMPT, CHAT, parse_boxes


def validate_pair(image, thermal):
    if not isinstance(image, Image.Image) or image.mode != 'RGB':
        raise TypeError('Expected original RGB PIL image')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Expected unchanged stored uint8 thermal pixels')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or image.size != (thermal.shape[1], thermal.shape[0]):
        raise ValueError('Original RGB/T dimensions differ; no external warp')
    if not np.array_equal(thermal[...,0], thermal[...,1]) or not np.array_equal(thermal[...,0], thermal[...,2]):
        raise ValueError('Thermal must repeat its first stored channel exactly')


def raw_sum(rgb, thermal):
    if rgb.shape != thermal.shape or rgb.ndim != 2 or rgb.shape[-1] != 2560:
        raise ValueError('Expected matching packed native E4B projected visual tokens')
    if rgb.dtype != thermal.dtype or rgb.device != thermal.device or rgb.dtype != torch.bfloat16:
        raise ValueError('Preserve native BF16 visual outputs on the same device')
    result = rgb + thermal
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite visual raw sum')
    return result


@contextmanager
def paired_features(model, thermal_inputs, state, tensors):
    native = model.get_image_features
    had = 'get_image_features' in model.__dict__
    previous = model.__dict__.get('get_image_features')
    thermal = native(thermal_inputs['pixel_values'], thermal_inputs['image_position_ids'], return_dict=True)
    state['thermal_encoder_calls'] += 1
    tensors['thermal_feature'] = thermal.pooler_output

    def encode(pixel_values, image_position_ids=None, **kwargs):
        if state['rgb_encoder_calls']:
            raise RuntimeError('Image encoded again during cached generation')
        if not torch.equal(image_position_ids, thermal_inputs['image_position_ids']):
            raise ValueError('RGB/T patch positions or padding differ')
        rgb = native(pixel_values, image_position_ids, **kwargs)
        state['rgb_encoder_calls'] += 1
        tensors['rgb_feature'] = rgb.pooler_output
        tensors['fused_feature'] = raw_sum(rgb.pooler_output, thermal.pooler_output)
        rgb.pooler_output = tensors['fused_feature']
        state['fusion_calls'] += 1
        return rgb

    model.get_image_features = encode
    try:
        yield
    finally:
        if had:
            model.get_image_features = previous
        else:
            delattr(model, 'get_image_features')


class Runtime(NativeRuntime):
    def __init__(self, checkpoint, device):
        super().__init__('gemma4_e4b', checkpoint, device)
        self._signature = self._parameters()
        self._lock = threading.Lock()
        self.last_fusion_audit = None

    def _parameters(self):
        return tuple((n, id(p), tuple(p.shape), str(p.dtype), str(p.device), p.requires_grad, p._version)
                     for n,p in self.model.named_parameters())

    @torch.inference_mode()
    def __call__(self, image, thermal, expression, seed):
        validate_pair(image, thermal)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent calls on one model copy are unsupported')
        handles = []
        state = dict(rgb_encoder_calls=0, thermal_encoder_calls=0, fusion_calls=0, language_prefill_checks=0)
        tensors = {}
        try:
            if self._signature != self._parameters() or self.model.training:
                raise RuntimeError('Frozen parameters or eval mode changed')
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            query = PROMPT.format(expression=expression)
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(self.device)
            width,height = image.size

            def prepare(im):
                messages = [{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':query}]}]
                return self.processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                    return_tensors='pt', **CHAT).to(self.device)

            inputs, tinputs = prepare(image), prepare(Image.fromarray(thermal))
            if set(inputs) != set(tinputs) or not {'input_ids','pixel_values','image_position_ids'} <= set(inputs):
                raise ValueError('Unexpected native processor fields')
            for key in inputs:
                if key != 'pixel_values' and not torch.equal(inputs[key], tinputs[key]):
                    raise ValueError('Native paired text, masks or patch positions differ: '+key)
            if inputs['pixel_values'].shape != tinputs['pixel_values'].shape:
                raise ValueError('Native patch shapes differ')
            base = self.model.model
            if inputs['input_ids'].shape[0] != 1:
                raise ValueError('Single-expression batch expected')
            multimodal = base.get_placeholder_mask(inputs['input_ids'])
            image_mask, video_mask, audio_mask = multimodal
            if video_mask.any() or audio_mask.any():
                raise ValueError('Expected image and text inputs only')
            pad_id = self.model.config.text_config.pad_token_id
            llm_ids = torch.where(image_mask, pad_id, inputs['input_ids'])
            text_embeds = base.get_input_embeddings()(llm_ids)
            # Native E4B per-layer inputs are derived from hard text / image PAD,
            # before image scatter. They are not a second text-conditioned branch.
            native_pli = base.language_model.get_per_layer_inputs(llm_ids, text_embeds)

            def consume(_module, args, kwargs):
                actual = kwargs.get('inputs_embeds')
                if actual is None:
                    raise RuntimeError('Native language model did not receive embeddings')
                if state['language_prefill_checks']:
                    return
                if 'fused_feature' not in tensors:
                    raise RuntimeError('Language prefill preceded visual fusion')
                expected = text_embeds.masked_scatter(image_mask.unsqueeze(-1).expand_as(text_embeds),
                    tensors['fused_feature'].to(text_embeds.dtype))
                if not torch.equal(actual, expected):
                    raise RuntimeError('Actual LLM slots differ from native text plus exact visual A+B')
                if not torch.equal(kwargs.get('per_layer_inputs'), native_pli):
                    raise RuntimeError('Native text per-layer inputs changed')
                state.update(language_prefill_checks=1, exact_raw_sum_consumed=True,
                    native_nonimage_embeddings_unchanged=True, native_per_layer_inputs_unchanged=True)
                tensors['actual_language_prefill'] = actual.detach().clone()
                tensors['native_text_embeddings'] = text_embeds.detach().clone()
                tensors['native_per_layer_inputs'] = native_pli.detach().clone()

            handles.append(base.language_model.register_forward_pre_hook(consume, with_kwargs=True))
            def consume_context(_module, args):
                if state.get('native_context_projection_consumed_sum'):
                    return
                if not state['language_prefill_checks'] or not torch.equal(args[0], tensors['actual_language_prefill']):
                    raise RuntimeError('Native per-layer context projection did not consume the fused prefill')
                state['native_context_projection_consumed_sum'] = True
            handles.append(base.language_model.per_layer_model_projection.register_forward_pre_hook(consume_context))
            torch.cuda.synchronize(self.device)
            preprocessed = time.perf_counter()
            with paired_features(base, tinputs, state, tensors):
                generated = self.model.generate(**inputs, generation_config=self.generation_config)
            torch.cuda.synchronize(self.device)
            finished = time.perf_counter()
            if tuple(state[k] for k in ('rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_checks')) != (1,1,1,1):
                raise RuntimeError('Native branch or first-consumer call count differs')
            if not state.get('native_context_projection_consumed_sum'):
                raise RuntimeError('Native per-layer context projection did not run')
            if self._signature != self._parameters():
                raise RuntimeError('Frozen parameter versions changed')
            ids = generated[0, inputs['input_ids'].shape[1]:]
            raw = self.processor.decode(ids, skip_special_tokens=False)
            structured = self.processor.parse_response(raw)
            response = structured.get('content','')
            if not isinstance(response,str):
                raise TypeError('Unexpected official structured response')
            state.update(feature_shape=list(tensors['fused_feature'].shape), dtype=str(tensors['fused_feature'].dtype),
                device=str(self.device), parameters_frozen=True, image_tokens=int(image_mask.sum()),
                fusion='raw A+B after native vision and embed_vision, before native image-slot scatter')
            self.last_fusion_audit = state
            audit = os.environ.get('GEMMA4_E4B_RGBT_AUDIT_DIR')
            if audit:
                path=Path(audit);path.mkdir(parents=True,exist_ok=True)
                payload={k:v.detach().cpu().clone() for k,v in tensors.items()}
                payload.update(inputs={k:v.detach().cpu().clone() for k,v in inputs.items()},
                    thermal_inputs={k:v.detach().cpu().clone() for k,v in tinputs.items()},state=state,
                    generated_ids=generated.detach().cpu(), expression=expression,query=query,seed=seed,
                    rgb_pixels_sha256=hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),
                    thermal_pixels_sha256=hashlib.sha256(thermal.tobytes()).hexdigest())
                torch.save(payload,path/f'{os.getpid()}_{seed}.pt')
            return dict(**parse_boxes(response,width,height),response=response,
                response_with_special_tokens=raw,structured_response=structured,query=query,seed=seed,
                original_size=[width,height],processor_tensor_shapes={k:list(v.shape) for k,v in inputs.items()},
                input_tokens=int(inputs['input_ids'].shape[1]),output_tokens=int(ids.shape[0]),
                image_token_count=int(image_mask.sum()),preprocessing_seconds=preprocessed-started,
                generation_seconds=finished-preprocessed,preprocessing_and_generation_seconds=finished-started,
                sample_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                sample_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        finally:
            for handle in handles:
                handle.remove()
            self._lock.release()
