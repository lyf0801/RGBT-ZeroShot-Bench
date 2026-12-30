"""Runtime-only RGB-T fusion for the original frozen VisionLLMv2 REC graph."""
import copy
import threading

import torch
import torch.nn.functional as F


def _add(left, right, label):
    if not torch.is_tensor(left) or not torch.is_tensor(right):
        raise TypeError(f'{label} outputs must be tensors')
    if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
        raise ValueError(f'{label} RGB/T feature shape, dtype, or device mismatch')
    fused = left + right
    if not torch.isfinite(fused).all():
        raise ValueError(f'{label} fused feature contains NaN or Inf')
    return fused


class Runtime:
    def __init__(self, model):
        self.model = model
        self.audit = None
        self._lock = threading.Lock()

    @torch.inference_mode()
    def __call__(self, batch, thermal_images, thermal_aug):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant VisionLLMv2 RGB-T request rejected')
        images = batch['images']
        images_aug = batch['images_aug']
        if len(images) != 1 or len(images_aug) != 1:
            raise ValueError('This evaluator expects one REC image at a time')
        rgb_tiles = images[0]
        if rgb_tiles.ndim != 4 or thermal_images.shape != rgb_tiles.shape:
            raise ValueError('RGB/T any-resolution tile tensors do not align')
        if thermal_aug.ndim != 3 or images_aug[0].shape != thermal_aug.shape:
            raise ValueError('RGB/T detector tensors do not align')
        if torch.equal(rgb_tiles, thermal_images) or torch.equal(images_aug[0], thermal_aug):
            raise ValueError('RGB and T input tensors unexpectedly match')

        audit = dict(clip_rgb_calls=0, clip_t_calls=0, clip_layer_count=0,
                     dino_rgb_calls=0, dino_t_calls=0,
                     clip_fusion_exact=False, dino_fusion_exact=False,
                     dino_position_unchanged=False, clip_decoder_consumer_exact=False,
                     detector_encoder_consumer_exact=False)
        state = {}
        vis_encoder = self.model.vis_encoder
        gdino = self.model.gdino.model
        gdino_backbone = gdino.backbone
        original_vis_forward = vis_encoder.forward
        original_backbone_forward = gdino_backbone.forward
        handles = []

        def fused_vis_forward(pixel_values, *args, **kwargs):
            if not torch.equal(pixel_values, rgb_tiles):
                raise ValueError('Native VisionLLMv2 did not pass the expected RGB tile tensor')
            rgb_out = original_vis_forward(pixel_values, *args, **kwargs)
            audit['clip_rgb_calls'] += 1
            t_out = original_vis_forward(thermal_images, *args, **kwargs)
            audit['clip_t_calls'] += 1
            rgb_hidden, t_hidden = rgb_out.hidden_states, t_out.hidden_states
            if rgb_hidden is None or t_hidden is None or len(rgb_hidden) != len(t_hidden):
                raise ValueError('CLIP hidden-state layer lists differ')
            fused_hidden = tuple(_add(a, b, f'CLIP hidden layer {i}')
                                 for i, (a, b) in enumerate(zip(rgb_hidden, t_hidden)))
            fused_out = copy.copy(rgb_out)
            fused_out.hidden_states = fused_hidden
            fused_out.last_hidden_state = fused_hidden[-1]
            if getattr(rgb_out, 'pooler_output', None) is not None:
                fused_out.pooler_output = _add(rgb_out.pooler_output, t_out.pooler_output,
                                               'CLIP pooled output')
            audit['clip_layer_count'] = len(fused_hidden)
            audit['clip_fusion_exact'] = all(
                torch.equal(value, left + right)
                for value, left, right in zip(fused_hidden, rgb_hidden, t_hidden))
            state['clip_hidden'] = fused_hidden
            return fused_out

        def fused_dino_backbone(pixel_values, pixel_mask):
            rgb_aug = images_aug[0].unsqueeze(0)
            if pixel_values.shape[0] != 1 or pixel_values.shape[1] != 3:
                raise ValueError('Expected one padded GroundingDINO RGB image')
            pad_h = pixel_values.shape[-2] - rgb_aug.shape[-2]
            pad_w = pixel_values.shape[-1] - rgb_aug.shape[-1]
            if pad_h < 0 or pad_w < 0:
                raise ValueError('GroundingDINO padded input is smaller than preprocessed RGB')
            rgb_aug = F.pad(rgb_aug, (0, pad_w, 0, pad_h), value=0.0)
            t_aug = F.pad(thermal_aug.unsqueeze(0), (0, pad_w, 0, pad_h), value=0.0)
            if not torch.equal(pixel_values, rgb_aug):
                raise ValueError('GroundingDINO did not receive the expected RGB detector tensor')
            rgb_features, rgb_positions = original_backbone_forward(pixel_values, pixel_mask)
            audit['dino_rgb_calls'] += 1
            t_features, t_positions = original_backbone_forward(t_aug, pixel_mask)
            audit['dino_t_calls'] += 1
            if len(rgb_features) != len(t_features) or len(rgb_positions) != len(t_positions):
                raise ValueError('GroundingDINO RGB/T pyramid lengths differ')
            fused_features = []
            for level, ((rgb_feature, rgb_mask), (t_feature, t_mask)) in enumerate(
                    zip(rgb_features, t_features)):
                if not torch.equal(rgb_mask, t_mask):
                    raise ValueError(f'GroundingDINO masks differ at level {level}')
                fused_features.append((_add(rgb_feature, t_feature, f'GroundingDINO level {level}'),
                                       rgb_mask))
            if any(not torch.equal(a, b) for a, b in zip(rgb_positions, t_positions)):
                raise ValueError('GroundingDINO position embeddings differ despite matched geometry')
            audit['dino_fusion_exact'] = all(
                torch.equal(fused[0], rgb[0] + thermal[0])
                for fused, rgb, thermal in zip(fused_features, rgb_features, t_features))
            audit['dino_position_unchanged'] = True
            state['dino_features'] = fused_features
            return fused_features, rgb_positions

        selected_layer = int(self.model.config.vis_output_layer)

        def check_bridge_input(module, args):
            if not args:
                raise ValueError('Vision-language bridge did not receive visual features')
            expected = state['clip_hidden'][selected_layer][:, 1:].to(self.model.llm.dtype)
            if self.model.use_pixelshuffle:
                raise ValueError('RGB-T evaluator has no registered pixel-shuffle path')
            if not torch.equal(args[0], expected):
                raise ValueError('Fused CLIP output did not reach the native vision-language bridge')
            state['bridge_input'] = expected

        def save_bridge_output(module, args, output):
            state['bridge_output'] = output

        def check_llm_image_embeddings(module, args, kwargs):
            embeds = kwargs.get('inputs_embeds')
            if embeds is None:
                raise ValueError('VisionLLMv2 language model did not receive inputs_embeds')
            image_ids = torch.where(batch['input_ids'][0] == self.model.imp_token_id)[0]
            expected = state['bridge_output'].reshape(-1, state['bridge_output'].shape[-1])
            if image_ids.numel() != expected.shape[0]:
                raise ValueError('Native image placeholder count differs from fused visual tokens')
            if not torch.equal(embeds[0, image_ids], expected):
                raise ValueError('Fused CLIP/projector tokens were not inserted into native LLM inputs')
            audit['clip_decoder_consumer_exact'] = True

        def check_dino_encoder(module, args, kwargs):
            actual = kwargs.get('vision_features')
            if actual is None:
                raise ValueError('GroundingDINO encoder did not receive visual features')
            fused_levels = state['dino_features']
            source_levels = fused_levels[1:]
            projected = []
            for level, (source, _) in enumerate(source_levels):
                projected.append(gdino.input_proj_vision[level](source))
            num_levels = gdino.config.num_feature_levels
            if num_levels > len(projected):
                original_count = len(projected)
                for level in range(original_count, num_levels):
                    if level == original_count:
                        source = gdino.input_proj_vision[level](fused_levels[-1][0])
                    else:
                        source = gdino.input_proj_vision[level](projected[-1])
                    projected.append(source)
            expected = torch.cat([x.flatten(2).transpose(1, 2) for x in projected], dim=1)
            if not torch.equal(actual, expected):
                raise ValueError('Fused detector pyramid did not reach the GroundingDINO encoder')
            audit['detector_encoder_consumer_exact'] = True

        try:
            vis_encoder.forward = fused_vis_forward
            gdino_backbone.forward = fused_dino_backbone
            handles.append(self.model.vl_bridge.register_forward_pre_hook(check_bridge_input))
            handles.append(self.model.vl_bridge.register_forward_hook(save_bridge_output))
            handles.append(self.model.llm.register_forward_pre_hook(check_llm_image_embeddings,
                                                                    with_kwargs=True))
            handles.append(gdino.encoder.register_forward_pre_hook(check_dino_encoder,
                                                                   with_kwargs=True))
            output = self.model(**batch, return_dict=True)
            required = ('clip_rgb_calls', 'clip_t_calls', 'dino_rgb_calls', 'dino_t_calls')
            if any(audit[key] != 1 for key in required):
                raise RuntimeError(f'Unexpected RGB-T visual branch calls: {audit}')
            if not all(audit[key] for key in ('clip_fusion_exact', 'dino_fusion_exact',
                                              'dino_position_unchanged',
                                              'clip_decoder_consumer_exact',
                                              'detector_encoder_consumer_exact')):
                raise RuntimeError(f'RGB-T fusion audit failed: {audit}')
            self.audit = audit
            return output, audit
        finally:
            for handle in handles:
                handle.remove()
            vis_encoder.forward = original_vis_forward
            gdino_backbone.forward = original_backbone_forward
            self._lock.release()
