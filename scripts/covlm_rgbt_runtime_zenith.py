"""Frozen CoVLM RGB-T: raw post-projection sum, native REC reranking.

Imports stay light so cached-response verification never loads a model. The
released RGB/T runtime supplies the unchanged strict loader and tokenizer.
All scoped model hooks restore their original bindings, including on errors.
"""
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

FEATURE_SHAPE = (1, 1, 256, 2560)
PIXEL_SHAPE = (1, 1, 1, 3, 224, 224)
NATIVE_FINGERPRINTS = {
    'scripts/covlm_runtime_zenith.py': 'd3b599944b6023a70d7fe6813f08a8693a1bd95a43a7a4a99b1ddcbbb572f4fd',
    'vendor/CoVLM_zenith/open_flamingo/src/flamingo.py': '55a452365510451d095211576249133bcafab0e96f6cfd21524189b4262b47b0',
    'vendor/CoVLM_zenith/open_flamingo/src/flamingo_lm.py': '60689c57da23fdeabc85bc6c864fe614850f2191af3eedf59f22330e19654ac6',
    'vendor/CoVLM_zenith/open_flamingo/src/factory.py': '41ad289160a837f56983315f85e48b2dae69ad6015bcc79f35824a415552669b',
}
ARTICLES = ('a', 'an', 'the', 'one', 'two', 'three', 'four', 'five', 'six',
            'seven', 'eight', 'nine', 'ten', 'several', 'some')


def verify_native_sources(root):
    actual = {}
    for relative, expected in NATIVE_FINGERPRINTS.items():
        actual[relative] = hashlib.sha256((Path(root) / relative).read_bytes()).hexdigest()
        if actual[relative] != expected:
            raise ValueError(f'Native CoVLM source changed; audit before reuse: {relative}')
    return actual


def normalize_expression(phrase):
    return phrase.rstrip('.').strip().replace('"', '').capitalize()


def rerank_expression(text):
    text = text.lower().strip()
    return text if text.split(' ')[0] in ARTICLES else 'a ' + text


def build_prompts(prefix, phrase, has_candidates=False):
    text = normalize_expression(phrase)
    prompt = f'{prefix}<|#object#|>{text}<|#endofobject#|><|#visual#|>'
    rerank = None
    if has_candidates:
        text = rerank_expression(text)
        rerank = f'{prefix}There is<|#object#|><|#previsual#|><|#prebox#|><|#object#|> {text}'
    return dict(prompt=prompt, rerank_prompt=rerank, processed_expression=text)


def parse_response(response, width, height):
    """Reconstruct native detector/NMS + score-filter + minimum-LM-loss choice.

    The response preserves the dtype of native arrays because half-threshold
    arithmetic must match the exact NumPy calculation in the native runtime.
    This does NOT replace the author rule with first-box or GT selection.
    """
    boxes = np.asarray(response['native_boxes_xyxy_224'],
                       dtype=response.get('native_boxes_dtype', 'float32')).reshape(-1, 4)
    scores = np.asarray(response['native_scores'],
                        dtype=response.get('native_scores_dtype', 'float32')).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError('Native boxes/scores length mismatch')
    candidates = [[float(b[0]) * width / 224, float(b[1]) * height / 224,
                   float(b[2]) * width / 224, float(b[3]) * height / 224] for b in boxes]
    kept = np.flatnonzero(scores >= scores[0] * 0.5).tolist() if len(scores) else []
    if response.get('retained_indices') != kept:
        raise ValueError('Saved candidates differ from the native half-first-score rule')
    losses = response['candidate_language_losses']
    if len(losses) != len(kept):
        raise ValueError('Every retained native candidate requires one language loss')
    chosen = None
    error = None
    if len(scores):
        if losses and all(math.isfinite(v) for v in losses):
            chosen = kept[int(np.argmin(losses))]
        else:
            error = 'Nonfinite/empty official candidate language losses'
    else:
        error = 'No candidate from official detector/NMS'
    if response.get('selected_index') != chosen:
        raise ValueError('Saved selected index differs from native language-loss argmin')
    pred = candidates[chosen] if chosen is not None else None
    if pred is not None and (not all(math.isfinite(v) for v in pred) or
                            pred[2] <= pred[0] or pred[3] <= pred[1]):
        pred = None
        error = 'Nonfinite or degenerate selected native box'
    return dict(pred_xyxy=pred, parse_error=error, candidate_boxes=candidates,
                candidate_scores=scores.tolist())


def validate_pair(rgb, thermal):
    if not isinstance(rgb, Image.Image) or rgb.mode != 'RGB':
        raise TypeError('RGB must be the original RGB-mode PIL image')
    if not isinstance(thermal, np.ndarray) or thermal.dtype != np.uint8:
        raise TypeError('Thermal must be a stored uint8 HWC array')
    if thermal.ndim != 3 or thermal.shape[2] != 3:
        raise ValueError('Thermal needs three repeated channels')
    if rgb.width <= 0 or rgb.height <= 0 or thermal.shape[:2] != (rgb.height, rgb.width):
        raise ValueError('Original RGB and T geometries must match')
    if not (np.array_equal(thermal[..., 0], thermal[..., 1]) and
            np.array_equal(thermal[..., 0], thermal[..., 2])):
        raise ValueError('Thermal must repeat the original first channel, not pseudocolor')


def raw_add(rgb, thermal):
    import torch
    if tuple(rgb.shape) != FEATURE_SHAPE or tuple(thermal.shape) != FEATURE_SHAPE:
        raise ValueError(f'Expected corresponding post-projection features {FEATURE_SHAPE}')
    if rgb.dtype != thermal.dtype or rgb.device != thermal.device or not torch.is_floating_point(rgb):
        raise ValueError('Corresponding features require identical floating dtype/device')
    return rgb + thermal


@contextmanager
def scoped_method(owner, name, replacement):
    missing = object()
    previous = owner.__dict__.get(name, missing)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if previous is missing:
            delattr(owner, name)
        else:
            setattr(owner, name, previous)


@contextmanager
def paired_projected_features(model, thermal_pixels, state, debug_capture=None):
    """Fuse every native encoding, including each candidate-reranking forward."""
    import torch
    original = model.vis_proj.forward

    def project(rgb_unprojected):
        rgb = original(rgb_unprojected)
        thermal_tokens = model.vision_encoder.visual(thermal_pixels.reshape(1, 3, 224, 224))[1]
        if tuple(thermal_tokens.shape) != (1, 256, 1024):
            raise ValueError(f'Unexpected native CoVLM visual output: {thermal_tokens.shape}')
        # Native _encode_vision_x: rearrange bTF -> b,T,F,v,d; mean the F axis.
        thermal_unprojected = thermal_tokens.reshape(1, 1, 1, 256, 1024).mean(2)
        thermal = original(thermal_unprojected)
        summed = raw_add(rgb, thermal)
        event = dict(phase=state['phase'], rgb_encoder_calls=1, thermal_encoder_calls=1,
                     raw_sum=True, feature_shape=list(summed.shape),
                     feature_dtype=str(summed.dtype), feature_device=str(summed.device),
                     native_condition_checks=0, actual_language_checks=0,
                     actual_detector_checks=0, roi_pool_checks=0, actual_roi_token_checks=0)
        state['events'].append(event)
        state['sum'] = summed.squeeze(1)
        if debug_capture is not None:
            debug_capture('vision224', rgb, thermal, summed)
        return summed

    with scoped_method(model.vis_proj, 'forward', project):
        yield


def _require_current_device(device):
    import torch
    if device.type != 'cuda' or device.index is None:
        raise ValueError('CoVLM RGB-T requires an explicit cuda:N device')
    if torch.cuda.current_device() != device.index:
        raise RuntimeError(f'Current CUDA device differs from CoVLM replica {device}')


class Runtime:
    def __init__(self, checkpoint, device, root):
        import torch
        from covlm_runtime_zenith import Runtime as NativeRuntime
        self.root = Path(root).resolve()
        if Path(checkpoint).resolve() != (self.root / 'checkpoints/covlm-2.8b').resolve():
            raise ValueError('Expected the current canonical CoVLM-2.8B checkpoint')
        source_hashes = verify_native_sources(self.root)
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        _require_current_device(self.device)
        self.native = NativeRuntime(Path(checkpoint), str(self.device), self.root)
        for name in ('model', 'processor', 'tokenizer', 'visual_tokens', 'media_id', 'object_id', 'size'):
            setattr(self, name, getattr(self.native, name))
        self.model.requires_grad_(False)
        parameters = list(self.model.parameters())
        if self.model.training or any(p.requires_grad or p.is_meta or p.dtype != torch.float32 or
                                      p.device != self.device for p in parameters):
            raise ValueError('Native CoVLM must be fully loaded frozen FP32 on its bound device')
        if (self.size, self.visual_tokens) != (224, 256):
            raise ValueError('Unexpected native CoVLM image size or visual token count')
        self.loading = dict(self.native.loading, all_parameters_frozen=True,
                            bound_device=str(self.device), native_source_sha256=source_hashes,
                            rgbt_adaptation='raw corresponding RGB+T after native vis_proj; author reranking retained')
        self.debug_capture = None
        self.last_fusion_audit = {}
        self._lock = threading.Lock()

    def __call__(self, rgb, thermal, expression):
        import torch
        validate_pair(rgb, thermal)
        _require_current_device(self.device)
        if not isinstance(expression, str):
            raise TypeError('Expected the original referring expression string')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent expressions cannot share a scoped CoVLM runtime')
        model = self.model
        first = model.lang_encoder._get_decoder_layers()[0]
        state = dict(events=[], sum=None, phase='detection')
        self.last_fusion_audit = {}
        original_encode = model._encode_vision_x
        original_roi = model._get_data_list_and_visual_tokens
        original_decoder_forward = first.decoder_layer.forward
        original_detector_forward = model.detection_head.forward
        try:
            frames = (rgb, Image.fromarray(thermal, mode='RGB'))
            pixels = [self.processor(frame.resize((self.size, self.size))).unsqueeze(0)
                      .unsqueeze(1).unsqueeze(0).to(self.device) for frame in frames]
            if any(tuple(p.shape) != PIXEL_SHAPE for p in pixels):
                raise ValueError('Native CoVLM processor output shape changed')
            prefix = f'{self.tokenizer.bos_token}<|#image#|>{self.tokenizer.pad_token*self.visual_tokens}<|#endofimage#|>'
            prompts = build_prompts(prefix, expression)

            def encode(*args, **kwargs):
                prior = len(state['events'])
                result = original_encode(*args, **kwargs)
                if len(state['events']) != prior + 1:
                    raise ValueError('Every native visual encoding must produce exactly one fused map')
                expected = state['sum']
                if not (torch.equal(model.image_embedding, expected) and torch.equal(first.vis_x, expected)):
                    raise ValueError('Native image_embedding/condition_vis_x does not consume the raw sum')
                state['events'][-1]['native_condition_checks'] += 1
                return result

            def roi(*args, **kwargs):
                value = kwargs['vision_x']
                if not torch.equal(value, state['sum']):
                    raise ValueError('Native rerank ROI pooling does not use the raw fused feature map')
                result = original_roi(*args, **kwargs)
                data, tokens = result
                all_boxes = kwargs['all_box_list']
                if len(all_boxes) == len(data) * 4:
                    all_boxes = np.asarray(all_boxes).reshape(-1, 4).tolist()
                if len(all_boxes) != len(data):
                    raise ValueError('Native rerank ROI metadata has unexpected box count')
                for item, token, raw_xyxy in zip(data, tokens, all_boxes):
                    feature = value[item[4]].reshape(16, 16, -1)
                    xyxy = (np.asarray(raw_xyxy) * 16).astype(int).clip(0, 15).tolist()
                    x1, y1, x2, y2 = xyxy
                    x2, y2 = max(x1, x2), max(y1, y2)
                    expected = feature[y1:y2+1, x1:x2+1].reshape(-1, feature.shape[-1]).mean(0)
                    if not torch.equal(token, expected):
                        raise ValueError('Native rerank ROI token differs from its fused-map region mean')
                    state['events'][-1]['roi_pool_checks'] += 1
                return result

            def language_input(*args, **kwargs):
                hidden = args[0] if args else kwargs['hidden_states']
                expected = state['sum']
                for batch, starts in enumerate(first.image_start_index_list):
                    for start in starts:
                        actual = hidden[batch, start:start+256]
                        if not torch.equal(actual, expected[0].to(actual.dtype)):
                            raise ValueError('Actual first decoder does not consume the 256 raw summed visual tokens')
                        state['events'][-1]['actual_language_checks'] += 1
                if first.visual_tokens is not None:
                    for token, (batch, index) in zip(first.visual_tokens, first.data_list):
                        actual = hidden[batch, index]
                        if not torch.equal(actual, token.to(actual.dtype)):
                            raise ValueError('Actual first decoder does not consume its fused-map ROI token')
                        state['events'][-1]['actual_roi_token_checks'] += 1
                return original_decoder_forward(*args, **kwargs)

            def detection_input(*args, **kwargs):
                xin = kwargs['xin'] if 'xin' in kwargs else args[0]
                expected = state['sum'].reshape(1, 16, 16, 2560).permute(0, 3, 1, 2)
                if not torch.equal(xin[0][:, :2560], expected.to(xin[0].dtype)):
                    raise ValueError('Native detector does not consume the raw fused visual map')
                state['events'][-1]['actual_detector_checks'] += 1
                return original_detector_forward(*args, **kwargs)

            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16), \
                    scoped_method(model, '_encode_vision_x', encode), \
                    scoped_method(model, '_get_data_list_and_visual_tokens', roi), \
                    scoped_method(first.decoder_layer, 'forward', language_input), \
                    scoped_method(model.detection_head, 'forward', detection_input), \
                    paired_projected_features(model, pixels[1], state, self.debug_capture):
                outputs = model(vision_x=pixels[0], labels=None, **self.native._encode(prompts['prompt']))
                boxes = np.asarray(outputs['boxes'])
                scores = np.asarray(outputs['scores'])
                del outputs
                kept = np.flatnonzero(scores >= scores[0] * 0.5).tolist() if len(scores) else []
                losses = []
                if len(scores):
                    prompts = build_prompts(prefix, expression, has_candidates=True)
                for index in kept:
                    state['phase'] = 'candidate_language_rerank'
                    enc = self.native._encode(prompts['rerank_prompt'])
                    added = [torch.tensor(boxes[index]/224).to(self.device).unsqueeze(0).clamp(0, 0.99)]
                    labels = enc['lang_x'].clone()
                    start_idx = (enc['lang_x'] == self.object_id).nonzero()[-1, -1]
                    labels[0, :start_idx+1] = -100
                    output = model(vision_x=pixels[0], labels=labels, added_bbox_list=added, **enc)
                    loss = output.loss.detach().cpu()
                    losses.append((loss.sum() / (loss != 0).sum()).item())
                    del output
            chosen = kept[int(np.argmin(losses))] if losses and all(math.isfinite(v) for v in losses) else None
            response = dict(native_boxes_xyxy_224=boxes.tolist(), native_scores=scores.tolist(),
                            native_boxes_dtype=str(boxes.dtype), native_scores_dtype=str(scores.dtype),
                            retained_indices=kept, candidate_language_losses=losses, selected_index=chosen)
            result = parse_response(response, rgb.width, rgb.height)
            if len(state['events']) != 1 + len(kept):
                raise ValueError('Native detector/rerank visual-encoding count changed')
            for i, event in enumerate(state['events']):
                if event['native_condition_checks'] != 1 or event['actual_language_checks'] != 1:
                    raise ValueError(f'Actual native language consumer not verified: {event}')
                if event['actual_detector_checks'] != (1 if i == 0 else 0):
                    raise ValueError(f'Unexpected native detector consumer count: {event}')
                if event['roi_pool_checks'] != (0 if i == 0 else 1) or event['actual_roi_token_checks'] != (0 if i == 0 else 1):
                    raise ValueError(f'Unexpected native rerank ROI consumer count: {event}')
            torch.cuda.synchronize(self.device)
            self.last_fusion_audit = dict(operation='F_RGB + F_T', feature_shape=list(FEATURE_SHAPE),
                fusion_boundary='native vis_proj output before squeeze and all language/detector/ROI consumers',
                events=state['events'], fusion_calls=len(state['events']),
                native_rerank_candidates=len(kept), native_detector_calls=1,
                actual_language_checks=sum(e['actual_language_checks'] for e in state['events']),
                actual_detector_checks=sum(e['actual_detector_checks'] for e in state['events']),
                roi_pool_checks=sum(e['roi_pool_checks'] for e in state['events']),
                actual_roi_token_checks=sum(e['actual_roi_token_checks'] for e in state['events']),
                current_cuda_device=int(torch.cuda.current_device()), all_parameters_frozen=True,
                model_precision='FP32 parameters; native FP16 autocast', source_size=list(rgb.size),
                position_embeddings='native CLIP position effects encoded separately in both branches and raw summed')
            result.update(prompts, response=response, raw_answer=response,
                          encoder_input_shape=list(pixels[0].shape), inference_seconds=time.perf_counter()-started)
            return result
        finally:
            self._lock.release()
