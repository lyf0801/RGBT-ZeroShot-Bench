"""Frozen Qwen2-VL visual-token sum for the UniVG-R1 RGB-T project adapter."""
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from univgr1_protocol import build_prompt, parse_response

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'checkpoints/univg-r1'


def raw_sum(rgb, thermal):
    if not torch.is_tensor(rgb) or not torch.is_tensor(thermal):
        raise TypeError('Native visual features must be tensors')
    if rgb.shape != thermal.shape or rgb.dtype != thermal.dtype or rgb.device != thermal.device:
        raise ValueError('RGB and thermal visual feature layouts differ')
    if not rgb.is_floating_point() or not torch.isfinite(rgb).all() or not torch.isfinite(thermal).all():
        raise ValueError('RGB-T visual features must be finite floating tensors')
    fused = rgb + thermal
    if not torch.isfinite(fused).all():
        raise ValueError('Fused visual features are non-finite')
    return fused


class Runtime:
    def __init__(self, device='cuda:0'):
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        torch.set_num_threads(4)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        self.processor = AutoProcessor.from_pretrained(
            CHECKPOINT, local_files_only=True, max_pixels=640000)
        self.model, self.loading = Qwen2VLForConditionalGeneration.from_pretrained(
            CHECKPOINT, torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',
            device_map={'': str(self.device)}, local_files_only=True,
            output_loading_info=True)
        if any(self.loading.get(k) for k in
               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError(f'Strict UniVG-R1 checkpoint loading failed: {self.loading}')
        self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):
            raise RuntimeError('Unresolved meta parameter in UniVG-R1 checkpoint')
        if self.model.config._attn_implementation != 'flash_attention_2':
            raise RuntimeError('UniVG-R1 official FlashAttention-2 path was not enabled')
        self.visual = self.model.visual
        self.decoder = self.model.model
        if self.decoder.config._attn_implementation != 'flash_attention_2':
            raise RuntimeError('UniVG-R1 language FlashAttention-2 path was not enabled')
        self.lock = threading.Lock()
        self.audit = None

    def _inputs(self, image, expression):
        messages = [dict(role='user', content=[
            dict(type='image', image=image),
            dict(type='text', text=build_prompt(expression)),
        ])]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        if video_inputs:
            raise ValueError('UniVG-R1 RGB-T evaluation expects one still image')
        inputs = self.processor(text=[prompt], images=image_inputs,
                                padding=True, return_tensors='pt').to(self.device)
        if 'pixel_values' not in inputs or 'image_grid_thw' not in inputs:
            raise ValueError('Native Qwen2-VL processor omitted image tensors/grid')
        return inputs, prompt

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_array, expression):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Concurrent UniVG-R1 RGB-T request is forbidden')
        visual_forward = self.visual.forward
        state = {}
        audit = dict(rgb_visual_calls=0, thermal_visual_calls=0,
                     fusion_calls=0, decoder_prefill_calls=0)
        handles = []
        had_instance_forward = 'forward' in self.visual.__dict__
        old_instance_forward = self.visual.__dict__.get('forward')
        try:
            with Image.open(rgb_path) as source:
                rgb_image = source.convert('RGB')
            width, height = rgb_image.size
            if (thermal_array.dtype != np.uint8 or thermal_array.shape != (height, width, 3)
                    or not np.array_equal(thermal_array[..., 0], thermal_array[..., 1])
                    or not np.array_equal(thermal_array[..., 0], thermal_array[..., 2])):
                raise ValueError('Thermal input must be original-size uint8 channel-0 repeated to RGB')

            rgb_inputs, rgb_chat_prompt = self._inputs(str(rgb_path), str(expression))
            thermal_image = Image.fromarray(thermal_array, mode='RGB')
            thermal_inputs, thermal_chat_prompt = self._inputs(thermal_image, str(expression))
            if rgb_chat_prompt != thermal_chat_prompt or set(rgb_inputs) != set(thermal_inputs):
                raise ValueError('Paired RGB/T prompt or processor fields differ')
            for key in set(rgb_inputs) - {'pixel_values'}:
                if not torch.equal(rgb_inputs[key], thermal_inputs[key]):
                    raise ValueError(f'Paired RGB/T processor field differs: {key}')
            if torch.equal(rgb_inputs.pixel_values, thermal_inputs.pixel_values):
                raise ValueError('RGB and thermal processor pixel tensors unexpectedly match')

            input_ids = rgb_inputs.input_ids
            image_grid = rgb_inputs.image_grid_thw
            if image_grid.shape != (1, 3):
                raise ValueError(f'Expected one native Qwen2-VL image grid: {image_grid.shape}')
            image_token_mask = input_ids == self.model.config.image_token_id
            if int(image_token_mask.sum()) != int(torch.prod(image_grid[0]).item() // 4):
                raise ValueError('Image token count does not match native merged visual grid')
            expected_positions, _ = self.model.get_rope_index(
                input_ids, image_grid, None, rgb_inputs.attention_mask)

            def fused_visual(pixel_values, grid_thw):
                if audit['fusion_calls']:
                    raise RuntimeError('Unexpected repeated visual prefill in one generation')
                expected_rgb_pixels = rgb_inputs.pixel_values.type(self.visual.get_dtype())
                if not torch.equal(pixel_values, expected_rgb_pixels):
                    raise ValueError('Native Qwen2-VL forward did not receive the RGB tensor')
                if not torch.equal(grid_thw, image_grid):
                    raise ValueError('Native Qwen2-VL forward changed the image grid')
                rgb_features = visual_forward(pixel_values, grid_thw=grid_thw)
                thermal_values = thermal_inputs.pixel_values.type(self.visual.get_dtype())
                thermal_features = visual_forward(thermal_values, grid_thw=thermal_inputs.image_grid_thw)
                fused_features = raw_sum(rgb_features, thermal_features)
                state.update(rgb=rgb_features, thermal=thermal_features, fused=fused_features)
                audit.update(rgb_visual_calls=1, thermal_visual_calls=1, fusion_calls=1,
                             raw_sum_exact=torch.equal(fused_features, rgb_features + thermal_features),
                             visual_feature_shape=list(fused_features.shape),
                             visual_feature_dtype=str(fused_features.dtype),
                             image_grid_thw=image_grid.tolist(),
                             visual_encoder_blocks=len(self.visual.blocks))
                return fused_features

            def decoder_prefill(module, args, kwargs):
                hidden = args[0] if args else kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1] != input_ids.shape[1]:
                    return
                expected = self.model.model.embed_tokens(input_ids).clone()
                expanded_mask = image_token_mask.unsqueeze(-1).expand_as(expected)
                expected = expected.masked_scatter(
                    expanded_mask, state['fused'].to(expected.device, expected.dtype).reshape(-1))
                position_ids = kwargs.get('position_ids')
                if position_ids is None or not torch.equal(position_ids, expected_positions):
                    raise ValueError('Native Qwen2-VL mRoPE positions changed')
                if not torch.equal(hidden, expected):
                    raise ValueError('Fused visual tokens did not reach the original decoder input')
                audit.update(decoder_prefill_calls=audit['decoder_prefill_calls'] + 1,
                             actual_decoder_inputs_exact=True,
                             native_text_slots_exact=True,
                             native_mrope_positions_exact=True)

            self.visual.forward = fused_visual
            handles.append(self.decoder.layers[0].register_forward_pre_hook(
                decoder_prefill, with_kwargs=True))
            generated = self.model.generate(**rgb_inputs, max_new_tokens=256)
            if any(audit[k] != 1 for k in
                   ('rgb_visual_calls', 'thermal_visual_calls', 'fusion_calls', 'decoder_prefill_calls')):
                raise RuntimeError(f'Unexpected native fusion/decode call counts: {audit}')
            response = self.processor.batch_decode(
                generated, skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]
            completion = self.processor.batch_decode(
                generated[:, rgb_inputs.input_ids.shape[1]:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0]
            parsed = parse_response(response, width, height)
            grid = image_grid[0].tolist()
            return dict(
                width=width, height=height, input_phrase=str(expression),
                task_prompt=build_prompt(str(expression)), prompt=build_prompt(str(expression)),
                actual_chat_prompt=rgb_chat_prompt, response=response, completion=completion,
                response_token_ids=generated[0].cpu().tolist(),
                input_tokens=int(rgb_inputs.input_ids.shape[1]),
                input_geometry=dict(original_size=[width, height], image_grid_thw=[grid],
                                    pixel_values_shape=list(rgb_inputs.pixel_values.shape),
                                    processor_max_pixels=640000),
                fusion='A+B', fusion_audit=audit, **parsed)
        finally:
            for handle in handles:
                handle.remove()
            if had_instance_forward:
                self.visual.forward = old_instance_forward
            else:
                self.visual.__dict__.pop('forward', None)
            self.lock.release()
