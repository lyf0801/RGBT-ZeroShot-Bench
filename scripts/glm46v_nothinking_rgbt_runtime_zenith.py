"""Current GLM non-thinking REC, frozen shared post-vision raw RGB+T sum."""
from contextlib import contextmanager
import hashlib, threading
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Glm4vForConditionalGeneration
from evaluate_glm46v_nothinking import PROMPT, REVISION, decode_boxes


def sample_seed(dataset, split, index):
    return int(hashlib.sha256(f'{dataset}/{split}/{index}'.encode()).hexdigest()[:8], 16)


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise ValueError('Original-size RGB PIL image required')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise ValueError('Stored uint8 thermal array required')
    if thermal.ndim != 3 or thermal.shape[2] != 3 or rgb.size != (thermal.shape[1], thermal.shape[0]):
        raise ValueError('Paired RGB/T geometry must match')
    if not (np.array_equal(thermal[...,0], thermal[...,1]) and np.array_equal(thermal[...,0], thermal[...,2])):
        raise ValueError('Thermal first channel must repeat three times')


def validate_inputs(rgb, thermal, merge_size):
    if set(rgb) != set(thermal):
        raise ValueError('Native RGB/T input keys differ')
    for key in rgb:
        if key != 'pixel_values' and not torch.equal(rgb[key], thermal[key]):
            raise ValueError('Native paired text/position/grid differs: '+key)
    if rgb['pixel_values'].shape != thermal['pixel_values'].shape:
        raise ValueError('Paired packed patch shape mismatch')
    grid = rgb['image_grid_thw']
    if tuple(grid.shape) != (1,3) or int(grid[0,0]) != 1 or any(int(x) <= 0 for x in grid[0]):
        raise ValueError('Exactly one positive still-image grid required')
    if any(int(v) % merge_size for v in grid[0,1:]):
        raise ValueError('Image spatial grid must match native merger')
    if rgb['pixel_values'].shape[0] != int(grid.prod()):
        raise ValueError('Patch count differs from grid')
    return int(grid.prod()) // merge_size**2


def raw_sum(rgb, thermal):
    if not isinstance(rgb, torch.Tensor) or not isinstance(thermal, torch.Tensor):
        raise TypeError('Expected native projected visual tensors')
    if rgb.ndim != 2 or rgb.shape != thermal.shape or rgb.dtype != thermal.dtype or rgb.device != thermal.device:
        raise ValueError('Paired projected features differ in shape/dtype/device')
    return rgb + thermal


@contextmanager
def fused_image_features(model, rgb, thermal, state, capture=None):
    core = model.model
    tokens = validate_inputs(rgb, thermal, int(core.visual.spatial_merge_size))
    mask = rgb['input_ids'] == model.config.image_token_id
    if int(mask.sum()) != tokens:
        raise ValueError('Image placeholder count differs from native merged grid')
    original = core.get_image_features
    had_override = 'get_image_features' in core.__dict__
    previous = core.__dict__.get('get_image_features')
    thermal_output = original(thermal['pixel_values'], thermal['image_grid_thw'], return_dict=True)
    thermal_features = thermal_output.pooler_output
    if not isinstance(thermal_features, tuple) or len(thermal_features) != 1:
        raise ValueError('Native one-image output expected')
    state['thermal_encoder_calls'] += 1

    def fused(pixel_values, image_grid_thw=None, **kwargs):
        if state['rgb_encoder_calls']:
            raise RuntimeError('Repeated image encoding during cached generation')
        if not torch.equal(image_grid_thw, rgb['image_grid_thw']) or not torch.equal(pixel_values, rgb['pixel_values']):
            raise ValueError('Native generation changed RGB image delivery')
        if kwargs.get('return_dict') is not True:
            raise ValueError('Expected native dictionary image feature interface')
        output = original(pixel_values, image_grid_thw, **kwargs)
        if not isinstance(output.pooler_output, tuple) or len(output.pooler_output) != 1:
            raise ValueError('Native one-image output expected')
        a, b = output.pooler_output[0], thermal_features[0]
        total = raw_sum(a, b)
        if total.shape != (tokens, model.config.text_config.hidden_size):
            raise ValueError('Native projected feature/token shape mismatch')
        output.pooler_output = (total,)
        state.update(rgb_encoder_calls=1, fusion_calls=1, feature_shape=list(total.shape),
                     feature_dtype=str(total.dtype), _fused=total)
        if capture is not None:
            capture('raw_sum', a, b, total)
        return output

    def language_prefill(module, args, kwargs):
        embeds = kwargs.get('inputs_embeds')
        if embeds is None or embeds.shape[1] != rgb['input_ids'].shape[1]:
            return
        if state['language_prefill_calls'] or '_fused' not in state:
            raise RuntimeError('Unexpected prefill order/count')
        expected = state['_fused'].to(device=embeds.device, dtype=embeds.dtype)
        if not torch.equal(embeds[mask], expected):
            raise RuntimeError('Actual language image slots differ from raw sum')
        native = core.get_input_embeddings()(rgb['input_ids'])
        if not torch.equal(embeds[~mask], native[~mask]):
            raise RuntimeError('Native non-image text/BOI/EOI embeddings changed')
        state.update(language_prefill_calls=1, language_image_slots_exact=True, nonimage_slots_native=True)
        if capture is not None:
            capture('language_slots', embeds[mask], expected, embeds[~mask])

    handle = core.language_model.register_forward_pre_hook(language_prefill, with_kwargs=True)
    core.get_image_features = fused
    try:
        yield
    finally:
        handle.remove()
        if had_override:
            core.get_image_features = previous
        else:
            delattr(core, 'get_image_features')


class Runtime:
    def __init__(self, checkpoint, device):
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.model, self.loading = Glm4vForConditionalGeneration.from_pretrained(
            str(checkpoint), dtype='auto', device_map={'': str(self.device)},
            local_files_only=True, output_loading_info=True)
        if any(self.loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError(self.loading)
        self.loading = {k: sorted(v) if isinstance(v, set) else v for k,v in self.loading.items()}
        self.model.requires_grad_(False).eval()
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        if self.model.dtype != torch.bfloat16 or self.model.config._attn_implementation != 'sdpa':
            raise ValueError('Current native BF16/SDPA execution required')
        self.lock = threading.Lock()
        self.signature = self.parameter_signature()
        self.last_fusion_audit = None
        self.debug_capture = None

    def parameter_signature(self):
        return tuple((n,id(p),tuple(p.shape),p.dtype,p.device,p.requires_grad,p._version)
                     for n,p in self.model.named_parameters())

    def prepare(self, image, expression):
        prompt = PROMPT.format(expression=expression)
        messages = [{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=True,
            return_tensors='pt').to(self.device)
        inputs.pop('token_type_ids', None)
        return inputs

    def __call__(self, rgb, thermal, expression, seed):
        validate_pair(rgb, thermal)
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Concurrent calls unsupported')
        state = dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0)
        self.last_fusion_audit = None
        try:
            torch.cuda.set_device(self.device)
            if self.model.training or self.parameter_signature() != self.signature:
                raise RuntimeError('Frozen native eval parameters changed')
            r = self.prepare(rgb, expression)
            t = self.prepare(Image.fromarray(thermal), expression)
            # Exactly the same per-expression seed and generation overrides as RGB/T.
            torch.manual_seed(seed)
            with torch.inference_mode(), fused_image_features(self.model, r, t, state, self.debug_capture):
                output = self.model.generate(**r, max_new_tokens=8192)
            if any(state[k] != 1 for k in ('rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls')):
                raise RuntimeError('Incomplete paired vision / native language assembly')
            response = self.processor.decode(output[0][r['input_ids'].shape[1]:], skip_special_tokens=False)
            pred, error = decode_boxes(response, *rgb.size)
            self.last_fusion_audit = {k:v for k,v in state.items() if not k.startswith('_')}
            return dict(query=PROMPT.format(expression=expression), response=response,
                pred_xyxy=pred, parse_error=error, thinking_mode='disabled',
                generated_tokens=int(output.shape[1]-r['input_ids'].shape[1]),
                grid_thws=r['image_grid_thw'].tolist(), seed=seed)
        finally:
            self.lock.release()
