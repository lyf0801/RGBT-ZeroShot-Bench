"""Frozen feature-sum adapter for official WeDetect Base-Uni + Ref-4B inference."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/WeDetect'))


def _sum_tree(rgb, thermal, label):
    if torch.is_tensor(rgb):
        if not torch.is_tensor(thermal):
            raise TypeError(f'{label}: RGB/T feature types differ')
        if rgb.shape != thermal.shape or rgb.dtype != thermal.dtype or rgb.device != thermal.device:
            raise ValueError(f'{label}: RGB/T feature shape, dtype, or device differs')
        return rgb + thermal
    if isinstance(rgb, (tuple, list)) and isinstance(thermal, type(rgb)) and len(rgb) == len(thermal):
        values = [_sum_tree(a, b, label) for a, b in zip(rgb, thermal)]
        return type(rgb)(values)
    raise TypeError(f'{label}: unsupported or mismatched feature structure')


def load_detector(device):
    from generate_proposal import SimpleYOLOWorldDetector

    checkpoint = ROOT / 'checkpoints/wedetect-base-uni/wedetect_base_uni.pth'
    model = SimpleYOLOWorldDetector(backbone_size='base', prompt_dim=768,
                                    num_prompts=256, num_proposals=100)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for key in list(state):
        if 'backbone' in key:
            state[key.replace('backbone.image_model.model.', 'backbone.')] = state.pop(key)
    for key in list(state):
        if 'bbox_head' in key:
            new = key.replace('bbox_head.head_module.', 'bbox_head.')
            for old, replacement in (('0.2.', '0.6.'), ('1.2.', '1.6.'), ('2.2.', '2.6.'),
                                     ('1.bn', '4'), ('1.conv', '3'), ('0.bn', '1'), ('0.conv', '0')):
                new = new.replace(old, replacement)
            state[new] = state.pop(key)
    info = model.load_state_dict(state, strict=False)
    allowed = {'backbone.norm.weight', 'backbone.norm.bias', 'backbone.head.weight', 'backbone.head.bias'}
    if info.missing_keys or set(info.unexpected_keys) != allowed:
        raise ValueError(f'WeDetect-Base-Uni checkpoint mismatch: {info}')
    model = model.eval().requires_grad_(False).to(device)
    return model, dict(missing_keys=info.missing_keys, unexpected_keys=info.unexpected_keys)


class WeDetectRGBTRuntime:
    def __init__(self, checkpoint, output, device):
        from transformers import AutoProcessor
        from wedetect_ref.models.qwen3vl_referring import Qwen3VLGroundingForConditionalGeneration
        from rexseek_resume import atomic_json

        self.output = Path(output)
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.detector, detector_info = load_detector(self.device)
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model, ref_info = Qwen3VLGroundingForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2',
            local_files_only=True, output_loading_info=True)
        if any(ref_info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError(f'WeDetect-Ref checkpoint mismatch: {ref_info}')
        self.model.eval().requires_grad_(False).to(self.device)
        self.object_token = self.processor.tokenizer.convert_tokens_to_ids('<object>')
        if self.object_token == self.processor.tokenizer.unk_token_id:
            raise ValueError('WeDetect-Ref checkpoint does not define the <object> token')
        self.model.model.object_token_id = self.object_token
        self._thermal_pixels = None
        self._thermal_grid = None
        self._qwen_calls = {'rgb': 0, 'thermal': 0, 'sum': 0}
        self._install_qwen_fusion()
        atomic_json(self.output / 'model_runtime.json', dict(
            ref_loading_info=ref_info, proposer_loading_info=detector_info,
            parameter_count=sum(parameter.numel() for parameter in self.model.parameters()),
            image_processor=self.processor.image_processor.to_dict(), object_token_id=self.object_token,
            precision='official BF16 Ref-4B and FP32 Base-Uni proposer',
            selection='native sigmoid classifier scores followed by CUDA torch.topk(k=1)',
            fusion='frozen RGB and repeated-channel T features summed before original consumers'))

    def _install_qwen_fusion(self):
        qwen_model = self.model.model
        original_get_image_features = qwen_model.get_image_features

        def fused_get_image_features(_model, rgb_pixels, rgb_grid=None):
            if self._thermal_pixels is None or self._thermal_grid is None:
                raise RuntimeError('RGB-T Ref visual encoding requires the paired thermal input')
            if rgb_pixels.shape != self._thermal_pixels.shape:
                raise ValueError('Ref RGB/T pixel tensor shapes differ')
            if rgb_grid is None or not torch.equal(rgb_grid.cpu(), self._thermal_grid.cpu()):
                raise ValueError('Ref RGB/T image_grid_thw differs')
            rgb_features = original_get_image_features(rgb_pixels, rgb_grid)
            thermal_features = original_get_image_features(self._thermal_pixels, self._thermal_grid)
            self._qwen_calls['rgb'] += 1
            self._qwen_calls['thermal'] += 1
            self._qwen_calls['sum'] += 1
            return _sum_tree(rgb_features, thermal_features, 'Qwen3-VL final/deep-stack visual features')

        qwen_model.get_image_features = MethodType(fused_get_image_features, qwen_model)

    def _baseuni_proposals(self, rgb_image, thermal_image):
        from generate_proposal import letterbox

        detector = self.detector
        rgb_lb, ratio, offset = letterbox(rgb_image, detector.img_size)
        thermal_lb, thermal_ratio, thermal_offset = letterbox(thermal_image, detector.img_size)
        if (ratio, offset, rgb_lb.size) != (thermal_ratio, thermal_offset, thermal_lb.size):
            raise ValueError('Base-Uni RGB/T letterbox geometry differs')

        def tensorize(image):
            return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).to(
                detector.embeddings.data.dtype) / 255.0

        rgb_input = tensorize(rgb_lb).unsqueeze(0).to(self.device)
        thermal_input = tensorize(thermal_lb).unsqueeze(0).to(self.device)
        original_backbone_forward = detector.backbone.forward
        calls = {'rgb': 0, 'thermal': 0, 'sum': 0}

        def paired_backbone(_backbone, pixels):
            calls['rgb'] += 1
            rgb_features = original_backbone_forward(pixels)
            thermal_features = original_backbone_forward(thermal_input)
            calls['thermal'] += 1
            fused = _sum_tree(rgb_features, thermal_features, 'Base-Uni ConvNeXt pyramid')
            calls['sum'] += 1
            return fused

        detector.backbone.forward = MethodType(paired_backbone, detector.backbone)
        try:
            with torch.inference_mode():
                features = detector.backbone(rgb_input)
                neck_features = detector.neck(features)
                results = detector.head_predict(neck_features)
        finally:
            detector.backbone.forward = original_backbone_forward
        if calls != {'rgb': 1, 'thermal': 1, 'sum': 1}:
            raise RuntimeError(f'Unexpected Base-Uni RGB-T calls: {calls}')

        boxes = results[0]['bboxes'].clone()
        boxes -= boxes.new_tensor([offset[0], offset[1], offset[0], offset[1]])
        boxes /= ratio
        boxes[:, 0::2].clamp_(0, rgb_image.width)
        boxes[:, 1::2].clamp_(0, rgb_image.height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[valid]
        return boxes.float().cpu().tolist(), [list(feature.shape) for feature in features], calls

    def _cached_proposals(self, rgb_image, thermal_image, filename):
        from rexseek_resume import atomic_json

        rgb_hash = hashlib.sha256(rgb_image.tobytes()).hexdigest()
        thermal_hash = hashlib.sha256(thermal_image.tobytes()).hexdigest()
        cache_key = hashlib.sha256(filename.encode('utf-8')).hexdigest()
        cache_file = self.output / 'proposal_cache' / f'{cache_key}.json'
        identity = dict(filename=filename, width=rgb_image.width, height=rgb_image.height,
                        rgb_pixels_sha256=rgb_hash, thermal_pixels_sha256=thermal_hash)
        if cache_file.exists():
            saved = json.loads(cache_file.read_text())
            if any(saved.get(key) != value for key, value in identity.items()):
                raise ValueError(f'RGB-T proposal cache identity changed: {filename}')
            return saved['boxes'], saved['backbone_shapes'], saved['branch_calls'], rgb_hash, thermal_hash
        boxes, shapes, calls = self._baseuni_proposals(rgb_image, thermal_image)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(cache_file, dict(**identity, boxes=boxes, backbone_shapes=shapes, branch_calls=calls))
        return boxes, shapes, calls, rgb_hash, thermal_hash

    @torch.inference_mode()
    def __call__(self, rgb_image, thermal_image, filename, expression):
        from wedetect_protocol import build_prompt
        from wedetect_ref.models.vision_process import process_vision_info

        self._qwen_calls = {'rgb': 0, 'thermal': 0, 'sum': 0}
        if rgb_image.size != thermal_image.size:
            raise ValueError(f'RGB/T image sizes differ: {rgb_image.size} vs {thermal_image.size}')
        boxes, proposal_shapes, proposal_calls, rgb_hash, thermal_hash = self._cached_proposals(
            rgb_image, thermal_image, filename)
        if not boxes:
            return dict(candidate_boxes=[], candidate_scores=[], selected_index=None,
                        proposal_boxes=[], rgb_pixels_sha256=rgb_hash,
                        thermal_pixels_sha256=thermal_hash,
                        fusion_audit=dict(proposal_backbone_shapes=proposal_shapes,
                                          proposal_calls=proposal_calls, qwen_calls=dict(self._qwen_calls)))

        def messages_for(image):
            return [
                {'role': 'user', 'content': [
                    {'type': 'image', 'image': image},
                    {'type': 'text', 'text': build_prompt(expression)},
                ]},
                {'role': 'assistant', 'content': [{'type': 'text', 'text': '<object>' * len(boxes)}]},
            ]

        rgb_messages = messages_for(rgb_image)
        thermal_messages = messages_for(thermal_image)
        rgb_images, rgb_videos = process_vision_info(rgb_messages, image_patch_size=16)
        thermal_images, thermal_videos = process_vision_info(thermal_messages, image_patch_size=16)
        rgb_text = [self.processor.apply_chat_template(rgb_messages, tokenize=False)]
        thermal_text = [self.processor.apply_chat_template(thermal_messages, tokenize=False)]
        if rgb_text != thermal_text:
            raise ValueError('Ref RGB/T prompt tokenization source differs')
        rgb_inputs = self.processor(text=rgb_text, images=rgb_images, videos=rgb_videos,
                                    return_tensors='pt', padding=True, do_resize=False).to(self.device)
        thermal_inputs = self.processor(text=thermal_text, images=thermal_images, videos=thermal_videos,
                                        return_tensors='pt', padding=True, do_resize=False).to(self.device)
        if not torch.equal(rgb_inputs['input_ids'], thermal_inputs['input_ids']):
            raise ValueError('Ref RGB/T input token IDs differ')
        if not torch.equal(rgb_inputs['image_grid_thw'].cpu(), thermal_inputs['image_grid_thw'].cpu()):
            raise ValueError('Ref RGB/T image grid differs after official preprocessing')
        if rgb_inputs['pixel_values'].shape != thermal_inputs['pixel_values'].shape:
            raise ValueError('Ref RGB/T patch tensor shapes differ after official preprocessing')

        proposals = [torch.tensor(boxes, device=self.device, dtype=self.model.dtype)]
        self._thermal_pixels = thermal_inputs['pixel_values']
        self._thermal_grid = thermal_inputs['image_grid_thw']
        self._qwen_calls = {'rgb': 0, 'thermal': 0, 'sum': 0}
        try:
            pred = self.model(**rgb_inputs, bboxes=proposals, ori_shapes=[rgb_image.size],
                              bboxes_id=self.object_token, image_inputs=rgb_images)
        finally:
            self._thermal_pixels = None
            self._thermal_grid = None
        token_mask = rgb_inputs['input_ids'] == self.object_token
        scores = pred.logits.sigmoid()[token_mask].view(-1)
        if len(scores) != len(boxes):
            raise ValueError(f'Ref classifier returned {len(scores)} scores for {len(boxes)} proposals')
        _, selected = torch.topk(scores, 1, dim=0)
        fusion_audit = dict(
            operator='F_RGB + F_T (raw elementwise sum; no learned layer)',
            base_uni='four native ConvNeXt stage maps summed before unchanged neck/head; 640x640 official letterbox',
            ref4b='Qwen3-VL final image tokens and every deep-stack feature level summed before native ROI/object/language consumers',
            baseuni_feature_shapes=proposal_shapes,
            baseuni_calls=proposal_calls,
            qwen_visual_calls=dict(self._qwen_calls),
            ref_grid=rgb_inputs['image_grid_thw'].cpu().tolist(),
            ref_pixel_shape=list(rgb_inputs['pixel_values'].shape),
        )
        return dict(candidate_boxes=proposals[0].float().cpu().tolist(),
                    candidate_scores=scores.float().cpu().tolist(), selected_index=int(selected.item()),
                    proposal_boxes=boxes, rgb_pixels_sha256=rgb_hash,
                    thermal_pixels_sha256=thermal_hash, fusion_audit=fusion_audit)
