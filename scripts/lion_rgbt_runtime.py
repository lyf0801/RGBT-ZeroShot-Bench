"""Frozen LION: sum BOTH EVA visual streams and RAM before their text interaction.

The question-conditioned QFormer and the T5 encoder/decoder run once. RAM tags
are decoded once from summed image features, never by unioning separate tags.
All scoped methods are restored even if a native forward raises an exception.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import tempfile
import threading

import numpy as np
import torch
from PIL import Image

from lion_runtime import LionRuntime as Original, parse_normalized_box

ROOT = Path(__file__).resolve().parents[1]
TASK = 'In the image <image>, can you locate {expression} and let me know its coordinates?'


def build_task(expression):
    return TASK.format(expression=expression)


def raw_sum(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise ValueError('Visual features must be tensors')
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError('Paired visual shape/dtype/device differ')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Nonfinite visual features')
    result = a + b
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite visual sum')
    return result


@contextmanager
def scoped_method(obj, name, replacement):
    existed = name in obj.__dict__
    old = obj.__dict__.get(name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        if existed:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


class Runtime(Original):
    def __init__(self, device='cuda:0'):
        from omegaconf import OmegaConf
        config = OmegaConf.load(ROOT / 'configs/lion_flant5xxl.yaml')
        assets = dict(bert_model='bert-base-uncased', vit_model='groundinggpt-aux/eva_vit_g.pth',
                      llm_model='flan-t5-xxl', ram_model='ram_swin_large_14m.pth',
                      pretrained='lion-flant5-xxl/LION-FlanT5-XXL.pth')
        for key, asset in assets.items():
            config.model[key] = str(ROOT / 'checkpoints' / asset)
        temp_root = ROOT.parents[1] / '.tmp/lion_rgbt'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            path = Path(directory) / 'config.yaml'
            OmegaConf.save(config, path)
            super().__init__(device, path)
        self.lock = threading.Lock()
        self.capture = False
        self.captured = {}
        if self.model.visual_input != 'ALL' or not self.model.enable_semantic_tags:
            raise ValueError('Expected native ALL streams and enabled semantic tags')

    def prepare(self, rgb_path, thermal):
        if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8 or thermal.ndim != 3 or thermal.shape[-1] != 3:
            raise ValueError('Expected original uint8 repeated3 thermal')
        if not np.array_equal(thermal[..., 0], thermal[..., 1]) or not np.array_equal(thermal[..., 0], thermal[..., 2]):
            raise ValueError('Thermal channels must repeat first stored channel')
        with Image.open(rgb_path) as image:
            rgb = image.convert('RGB')
        t_image = Image.fromarray(thermal)
        if rgb.size != t_image.size:
            raise ValueError('Paired original image dimensions differ; no silent warp')
        return dict(rgb=self.processor(rgb).unsqueeze(0).to(self.device),
                    thermal=self.processor(t_image).unsqueeze(0).to(self.device),
                    ram_rgb=self.model.ram_processor(rgb).unsqueeze(0).to(self.device),
                    ram_thermal=self.model.ram_processor(t_image).unsqueeze(0).to(self.device))

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal, phrase):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('One LION request at a time')
        self.captured = {}
        audit = dict(eva_rgb_calls=0, eva_thermal_calls=0, qformer_consumer_calls=0,
                     aggregator_rgb_calls=0, aggregator_thermal_calls=0,
                     ram_rgb_calls=0, ram_thermal_calls=0, ram_consumer_calls=0, t5_encoder_calls=0)
        self.last_fusion_audit = audit
        try:
            if self.model.training or any(p.requires_grad for p in self.model.parameters()):
                raise ValueError('Frozen evaluation model required')
            pixels = self.prepare(rgb_path, thermal)
            model = self.model
            ram = model.ram_model
            state = {}
            original_eva = model.visual_encoder.forward
            original_ram = ram.visual_encoder.forward
            original_ram_proj = ram.image_proj.forward
            original_tag_head = ram.tagging_head.forward
            original_ln = model.ln_vision.forward
            original_adapter = model.adapter_proj.forward
            original_qformer = model.Qformer.bert.forward
            original_encode = model.encode_img
            original_t5_encoder = model.t5_model.encoder.forward

            def capture(name, value):
                if self.capture:
                    self.captured[name] = value.detach().clone() if isinstance(value, torch.Tensor) else value

            def eva(image, *args, **kwargs):
                if audit['eva_rgb_calls'] or not torch.equal(image, pixels['rgb']):
                    raise ValueError('Unexpected native EVA input/call count')
                rgb_bundle = original_eva(image, *args, **kwargs)
                t_bundle = original_eva(pixels['thermal'], *args, **kwargs)
                if not isinstance(rgb_bundle, tuple) or len(rgb_bundle) != 2 or len(rgb_bundle[1]) != len(t_bundle[1]):
                    raise ValueError('Native EVA multi-level return contract differs')
                state['eva_rgb'], state['eva_t'] = rgb_bundle, t_bundle
                audit['eva_rgb_calls'] += 1
                audit['eva_thermal_calls'] += 1
                audit['eva_level_count'] = len(rgb_bundle[1])
                return rgb_bundle

            def ln(image):
                if not torch.equal(image, state['eva_rgb'][0]):
                    raise ValueError('Unexpected native QFormer visual input')
                a = original_ln(image)
                b = original_ln(state['eva_t'][0])
                state['qformer_sum'] = raw_sum(a, b)
                audit['qformer_raw_sum_exact'] = True
                audit['qformer_feature_shape'] = list(a.shape)
                for name, value in [('qformer_rgb', a), ('qformer_thermal', b), ('qformer_fused', state['qformer_sum'])]:
                    capture(name, value)
                return state['qformer_sum']

            def adapter(image):
                a = original_adapter(image)
                levels = state['eva_t'][1]
                b = original_adapter(model.ln_adapter(model.fusion_adapter(levels[38], [levels[28], levels[18]])))
                state['aggregator_sum'] = raw_sum(a, b)
                audit['aggregator_rgb_calls'] += 1
                audit['aggregator_thermal_calls'] += 1
                audit['aggregator_raw_sum_exact'] = True
                audit['aggregator_levels'] = [38, 28, 18]
                audit['aggregator_feature_shape'] = list(a.shape)
                for name, value in [('aggregator_rgb', a), ('aggregator_thermal', b), ('aggregator_fused', state['aggregator_sum'])]:
                    capture(name, value)
                return state['aggregator_sum']

            def qformer(*args, **kwargs):
                if not torch.equal(kwargs['encoder_hidden_states'], state['qformer_sum']):
                    raise ValueError('QFormer did not receive raw visual sum')
                audit['qformer_consumer_calls'] += 1
                audit['actual_qformer_features_exact'] = True
                return original_qformer(*args, **kwargs)

            def ram_visual(image):
                if audit['ram_rgb_calls'] or not torch.equal(image, pixels['ram_rgb']):
                    raise ValueError('Unexpected native RAM visual input/call count')
                a = original_ram(image)
                state['ram_t'] = original_ram(pixels['ram_thermal'])
                audit['ram_rgb_calls'] += 1
                audit['ram_thermal_calls'] += 1
                return a

            def ram_projection(image):
                a = original_ram_proj(image)
                b = original_ram_proj(state['ram_t'])
                state['ram_sum'] = raw_sum(a, b)
                audit['ram_raw_sum_exact'] = True
                audit['ram_feature_shape'] = list(a.shape)
                for name, value in [('ram_rgb', a), ('ram_thermal', b), ('ram_fused', state['ram_sum'])]:
                    capture(name, value)
                return state['ram_sum']

            def tag_head(*args, **kwargs):
                if not torch.equal(kwargs['encoder_hidden_states'], state['ram_sum']):
                    raise ValueError('RAM tagging head did not receive raw image sum')
                audit['ram_consumer_calls'] += 1
                audit['actual_ram_features_exact'] = True
                return original_tag_head(*args, **kwargs)

            def encode(image, question):
                if question != [build_task(phrase)]:
                    raise ValueError('Native question differs')
                out = original_encode(image, question)
                state['t5_image'], state['t5_image_atts'] = out
                n = model.query_tokens.shape[1]
                if not torch.equal(out[0][:, n:], state['aggregator_sum']):
                    raise ValueError('T5 image prefix omits summed aggregator')
                capture('t5_image', out[0])
                return out

            def t5_encoder(*args, **kwargs):
                actual = kwargs['inputs_embeds']
                n = state['t5_image'].shape[1]
                if not torch.equal(actual[:, :n], state['t5_image']):
                    raise ValueError('T5 encoder image prefix differs')
                # Rebuild native tags/question text and soft hint, independently
                # of the image prefix. This is text once, not frozen text states.
                prompts = model._insert_tags({'tags': state['tags']}, [build_task(phrase)])
                tokens = model.t5_tokenizer(prompts, padding='longest', return_tensors='pt').to(self.device)
                text = model.t5_model.encoder.embed_tokens(tokens.input_ids)
                model._insert_softTagHint(None, tokens, text)
                expected = torch.cat([state['t5_image'], text], dim=1)
                mask = torch.cat([state['t5_image_atts'], tokens.attention_mask], dim=1)
                if not torch.equal(actual, expected) or not torch.equal(kwargs['attention_mask'], mask):
                    raise ValueError('Native single text/soft hint or T5 mask differs')
                audit['actual_t5_image_text_mask_exact'] = True
                audit['t5_encoder_calls'] += 1
                capture('t5_inputs_embeds', actual)
                capture('t5_attention_mask', mask)
                return original_t5_encoder(*args, **kwargs)

            original_tags = model.generate_tags

            def tags(*args, **kwargs):
                state['tags'] = original_tags(*args, **kwargs)
                return state['tags']

            with ExitStack() as stack:
                for obj, name, replacement in [
                    (model.visual_encoder, 'forward', eva), (model.ln_vision, 'forward', ln),
                    (model.adapter_proj, 'forward', adapter), (model.Qformer.bert, 'forward', qformer),
                    (ram.visual_encoder, 'forward', ram_visual), (ram.image_proj, 'forward', ram_projection),
                    (ram.tagging_head, 'forward', tag_head), (model, 'encode_img', encode),
                    (model, 'generate_tags', tags), (model.t5_model.encoder, 'forward', t5_encoder)]:
                    stack.enter_context(scoped_method(obj, name, replacement))
                result = super().__call__(rgb_path, phrase)
            if any(audit[name] != 1 for name in ['eva_rgb_calls', 'eva_thermal_calls', 'aggregator_rgb_calls',
                                                'aggregator_thermal_calls', 'qformer_consumer_calls', 'ram_rgb_calls',
                                                'ram_thermal_calls', 'ram_consumer_calls', 't5_encoder_calls']):
                raise ValueError('Missing/repeated native fusion consumers')
            if self.capture:
                self.captured['pixels'] = {key: value.detach().clone() for key, value in pixels.items()}
            return dict(result, task=build_task(phrase), prompt=model._insert_tags({'tags': result['tags']}, [build_task(phrase)])[0],
                        input_phrase=phrase, fusion_audit=audit)
        finally:
            self.lock.release()
