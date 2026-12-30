"""Frozen-feature RGB-T adapter for VLX-Seek 1.5 + WeDetect-Uni."""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import sys
from pathlib import Path
from types import MethodType

import torch
from PIL import Image


def _sum_features(rgb, thermal, label):
    if isinstance(rgb, (tuple, list)):
        if not isinstance(thermal, (tuple, list)) or len(rgb) != len(thermal):
            raise ValueError(f'{label}: feature pyramid structure mismatch')
        return type(rgb)(_sum_features(a, b, label) for a, b in zip(rgb, thermal))
    if not torch.is_tensor(rgb) or not torch.is_tensor(thermal):
        raise TypeError(f'{label}: expected tensor features')
    if rgb.shape != thermal.shape or rgb.dtype != thermal.dtype or rgb.device != thermal.device:
        raise ValueError(f'{label}: feature shape/dtype/device mismatch: {rgb.shape}/{thermal.shape} vs {thermal.shape}/{thermal.dtype}/{thermal.device}')
    return rgb + thermal


class Runtime:
    def __init__(self, checkpoint, proposal_checkpoint, device, root):
        self.root = Path(root)
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        sys.path.insert(0, str(self.root / 'vendor/VLXSeek_zenith'))

        self.detector, self.detector_meta = self._load_detector(Path(proposal_checkpoint))
        from vlx_seek_worker import VLXSeekWorker
        from vlx_seek.models.vlx_seek_1_5 import VLXSeek1_5ForCausalLM

        original_loader = VLXSeek1_5ForCausalLM.from_pretrained
        loading = {}

        def checked_loader(*args, **kwargs):
            kwargs['output_loading_info'] = True
            model, info = original_loader(*args, **kwargs)
            loading.update(info)
            if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError(f'Non-strict VLX checkpoint load: {info}')
            return model

        VLXSeek1_5ForCausalLM.from_pretrained = staticmethod(checked_loader)
        # Each data-parallel rank owns a complete TP=1 model. The author loader
        # reads WORLD_SIZE as its model TP degree; keep that scope distinct from
        # the evaluator's already initialized data-parallel process group.
        data_world = os.environ.get('WORLD_SIZE')
        try:
            os.environ['WORLD_SIZE'] = '1'
            self.worker = VLXSeekWorker(str(checkpoint), device=str(self.device), tp_size=1)
        finally:
            if data_world is None:
                os.environ.pop('WORLD_SIZE', None)
            else:
                os.environ['WORLD_SIZE'] = data_world
            VLXSeek1_5ForCausalLM.from_pretrained = original_loader

        self.worker.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.worker.model.parameters()):
            raise ValueError('VLX model has unloaded meta parameters')
        self._install_vlx_fusion()
        self._thermal_image = None
        self._thermal_aux = None
        self._counts = {}
        self.last_fusion_audit = None
        self.loading = {
            'official_pipeline': 'WeDetect-Base-Uni + VLX-Seek grounding_single',
            'fusion': 'frozen RGB and repeated-channel thermal features summed before native consumers',
            'proposal_checkpoint': str(proposal_checkpoint),
            'proposal_loading': self.detector_meta,
            'vlx_loading': {k: sorted(v) if isinstance(v, set) else v for k, v in loading.items()},
            'precision': 'VLX BF16; WeDetect native checkpoint dtype',
            'attention': 'official VLX flash_attention_2 configuration',
        }

    def _load_detector(self, checkpoint):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        module_path = self.root / 'vendor/VLXSeek_zenith/detect_tools/WeDetect/generate_proposal.py'
        spec = importlib.util.spec_from_file_location('vlx_rgbt_generate_proposal', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.SimpleYOLOWorldDetector(backbone_size='base', prompt_dim=768,
                                                num_prompts=256, num_proposals=100)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = state.get('state_dict', state)
        for key in list(state):
            if 'backbone' in key:
                new_key = key.replace('backbone.image_model.model.', 'backbone.')
                state[new_key] = state.pop(key)
        for key in list(state):
            if 'bbox_head' in key:
                new_key = key.replace('bbox_head.head_module.', 'bbox_head.')
                for old, new in (('0.2.', '0.6.'), ('1.2.', '1.6.'), ('2.2.', '2.6.'),
                                 ('1.bn', '4'), ('1.conv', '3'), ('0.bn', '1'), ('0.conv', '0')):
                    new_key = new_key.replace(old, new)
                state[new_key] = state.pop(key)
        incompatible = model.load_state_dict(state, strict=False)
        model.to(self.device).eval().requires_grad_(False)
        self.proposal_module = module
        return model, {'missing_keys': incompatible.missing_keys,
                       'unexpected_keys': incompatible.unexpected_keys}

    def _install_vlx_fusion(self):
        model = self.worker.model
        tower = model.get_vision_tower()
        original_get = tower.get_image_features

        def fused_get(_tower, rgb_pixels, rgb_grid=None):
            if self._thermal_image is None:
                raise RuntimeError('Thermal primary image not set for paired VLX encoding')
            rgb_embeds, rgb_output = original_get(rgb_pixels, rgb_grid)
            thermal = _tower.image_processor.preprocess(self._thermal_image, return_tensors='pt')
            thermal_grid = thermal['image_grid_thw']
            if not torch.equal(rgb_grid.cpu(), thermal_grid.cpu()):
                raise ValueError('VLX primary RGB/T image grids differ')
            thermal_embeds, _ = original_get(thermal['pixel_values'], thermal_grid)
            fused = _sum_features(rgb_embeds, thermal_embeds, 'VLX primary pooled tokens')
            rgb_output.pooler_output = fused
            self._counts['vlx_primary_rgb'] = self._counts.get('vlx_primary_rgb', 0) + 1
            self._counts['vlx_primary_thermal'] = self._counts.get('vlx_primary_thermal', 0) + 1
            self._counts['vlx_primary_sum'] = self._counts.get('vlx_primary_sum', 0) + 1
            self._counts['vlx_primary_shapes'] = [list(x.shape) for x in rgb_embeds]
            return fused, rgb_output

        tower.get_image_features = MethodType(fused_get, tower)

        aux = model.get_vision_tower_aux()
        if aux is None:
            raise ValueError('Expected VLX auxiliary C-RADIO vision tower')
        original_aux = aux.forward

        def fused_aux(_aux, rgb_images):
            if self._thermal_aux is None:
                raise RuntimeError('Thermal auxiliary image not set for paired VLX encoding')
            rgb_result = original_aux(rgb_images)
            thermal_result = original_aux([self._thermal_aux])
            if len(rgb_result) != len(thermal_result):
                raise ValueError('VLX auxiliary RGB/T batch size mismatch')
            fused_results = []
            for rgb_item, thermal_item in zip(rgb_result, thermal_result):
                rgb_maps = rgb_item['image_features']
                thermal_maps = thermal_item['image_features']
                item = dict(rgb_item)
                item['image_features'] = _sum_features(rgb_maps, thermal_maps, 'VLX C-RADIO maps')
                fused_results.append(item)
            self._counts['vlx_aux_rgb'] = self._counts.get('vlx_aux_rgb', 0) + 1
            self._counts['vlx_aux_thermal'] = self._counts.get('vlx_aux_thermal', 0) + 1
            self._counts['vlx_aux_sum'] = self._counts.get('vlx_aux_sum', 0) + 1
            self._counts['vlx_aux_shapes'] = [list(x.shape) for x in rgb_result[0]['image_features']]
            return fused_results

        aux.forward = MethodType(fused_aux, aux)

    def _fused_proposals(self, rgb_image, thermal_image):
        module = self.proposal_module
        detector = self.detector
        letterbox = module.letterbox
        rgb_lb, ratio, offset = letterbox(rgb_image, detector.img_size)
        thermal_lb, thermal_ratio, thermal_offset = letterbox(thermal_image, detector.img_size)
        if (ratio, offset, rgb_lb.size) != (thermal_ratio, thermal_offset, thermal_lb.size):
            raise ValueError('WeDetect RGB/T letterbox geometry differs')

        def tensorize(image):
            return torch.tensor(__import__('numpy').array(image)).permute(2, 0, 1).to(
                detector.embeddings.data.dtype) / 255.0

        rgb_input = tensorize(rgb_lb).unsqueeze(0).to(self.device)
        thermal_input = tensorize(thermal_lb).unsqueeze(0).to(self.device)
        original_backbone_forward = detector.backbone.forward
        counts = {'rgb': 0, 'thermal': 0, 'sum': 0}

        def paired_backbone(_backbone, x):
            counts['rgb'] += 1
            rgb_feats = original_backbone_forward(x)
            thermal_feats = original_backbone_forward(thermal_input)
            counts['thermal'] += 1
            fused = _sum_features(rgb_feats, thermal_feats, 'WeDetect ConvNeXt pyramid')
            counts['sum'] += 1
            return fused

        detector.backbone.forward = MethodType(paired_backbone, detector.backbone)
        try:
            with torch.inference_mode():
                features = detector.backbone(rgb_input)
                features = detector.neck(features)
                results = detector.head_predict(features)
        finally:
            detector.backbone.forward = original_backbone_forward
        if counts != {'rgb': 1, 'thermal': 1, 'sum': 1}:
            raise RuntimeError(f'Unexpected WeDetect fusion calls: {counts}')

        result = results[0]
        boxes = result['bboxes']
        boxes -= boxes.new_tensor([offset[0], offset[1], offset[0], offset[1]])
        boxes /= ratio
        boxes[:, 0::2].clamp_(0, rgb_image.width)
        boxes[:, 1::2].clamp_(0, rgb_image.height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[valid]
        self._counts['wedetect_rgb'] = self._counts.get('wedetect_rgb', 0) + 1
        self._counts['wedetect_thermal'] = self._counts.get('wedetect_thermal', 0) + 1
        self._counts['wedetect_sum'] = self._counts.get('wedetect_sum', 0) + 1
        self._counts['wedetect_shapes'] = [list(x.shape) for x in features]
        return boxes.float().cpu().tolist()

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_path, phrase):
        self._counts = {}
        with Image.open(rgb_path) as source:
            rgb_image = source.convert('RGB')
        with Image.open(thermal_path) as source:
            thermal_image = source.convert('RGB')
        if rgb_image.size != thermal_image.size:
            raise ValueError(f'RGB/T source dimensions differ: {rgb_image.size} vs {thermal_image.size}')
        boxes = self._fused_proposals(rgb_image, thermal_image)
        auxiliary = self.worker.image_processor_aux.preprocess(thermal_image, return_tensors='pt')
        self._thermal_image = thermal_image
        self._thermal_aux = auxiliary['pixel_values'][0].to(self.device)
        try:
            result = self.worker.ground(rgb_image, boxes, phrase, temperature=0.0, top_p=1.0,
                                        max_new_tokens=2048)
        finally:
            self._thermal_image = None
            self._thermal_aux = None
        candidates = []
        for item in result.get('result_bbox_list', []):
            box = [float(item[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
            if all(math.isfinite(v) for v in box) and 0 <= box[0] < box[2] <= rgb_image.width and 0 <= box[1] < box[3] <= rgb_image.height:
                candidates.append(box)
        expected = {'wedetect_rgb': 1, 'wedetect_thermal': 1, 'wedetect_sum': 1,
                    'vlx_primary_rgb': 1, 'vlx_primary_thermal': 1, 'vlx_primary_sum': 1,
                    'vlx_aux_rgb': 1, 'vlx_aux_thermal': 1, 'vlx_aux_sum': 1}
        if any(self._counts.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f'Unexpected RGB-T visual branch calls: {self._counts}')
        self.last_fusion_audit = dict(
            operator='F_RGB + F_T (raw sum, no averaging)',
            branch_calls=self._counts,
            branches={
                'WeDetect-Uni': 'four native ConvNeXt maps summed before unchanged neck/head; native 640 letterbox and top-100 proposals',
                'VLX primary': 'Qwen3.5-VL pooled token features summed before unchanged VLX mm_projector and native language insertion',
                'VLX auxiliary': 'C-RADIO pyramid maps summed before unchanged ROI visual-prompt extractor/projector',
            },
            candidate_count=len(boxes), selected_prediction='first valid model-selected native result_bbox_list box',
        )
        return dict(pred_xyxy=candidates[0] if candidates else None, candidate_boxes=candidates,
                    response=result['answer'], parse_error=None if candidates else 'no_selected_region',
                    proposal_boxes=boxes, prompt_tokens=result['prompt_tokens'],
                    completion_tokens=result['completion_tokens'], fusion_audit=self.last_fusion_audit)
