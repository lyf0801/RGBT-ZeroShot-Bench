"""Frozen VisCoT RGB-T feature sum before native LLaVA image-token insertion."""
import threading

import numpy as np
import torch
from PIL import Image

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import process_images, tokenizer_image_token

from rec_offline_alignment_policy import viscot_author_box


def raw_sum(rgb, thermal):
    if not torch.is_tensor(rgb) or not torch.is_tensor(thermal):
        raise TypeError('Native visual features must be tensors')
    if rgb.shape != thermal.shape or rgb.dtype != thermal.dtype or rgb.device != thermal.device:
        raise ValueError('RGB and T projected feature shapes/dtypes/devices differ')
    if not rgb.is_floating_point() or not torch.isfinite(rgb).all() or not torch.isfinite(thermal).all():
        raise ValueError('RGB-T features must be finite floating tensors')
    fused = rgb + thermal
    if not torch.isfinite(fused).all():
        raise ValueError('RGB-T fused feature tensor is non-finite')
    return fused


class Runtime:
    def __init__(self, tokenizer, model, image_processor, device):
        self.tokenizer = tokenizer
        self.model = model
        self.image_processor = image_processor
        self.device = torch.device(device)
        self.core = model.get_model()
        self.vision_tower = model.get_vision_tower()
        self.projector = self.core.mm_projector
        self.lock = threading.Lock()
        self.last_audit = None
        if self.vision_tower.select_layer != -2 or self.vision_tower.select_feature != 'patch':
            raise ValueError('Expected official VisCoT CLIP hidden_states[-2] patch selection')
        if model.config.mm_projector_type != 'mlp2x_gelu':
            raise ValueError('Expected original VisCoT 2-layer GELU projector')
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError('RGB-T evaluation requires the original frozen checkpoint')

    def make_prompt(self, expression):
        prompt = f'Locate the region this sentence describes: {str(expression).strip().lower()}. Please provide the bounding box coordinates.'
        conversation = conv_templates['vicuna_v1'].copy()
        conversation.append_message(conversation.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + prompt)
        conversation.append_message(conversation.roles[1], None)
        return prompt, conversation

    def image_tensor(self, image):
        tensor = process_images([image], self.image_processor, self.model.config)[0].unsqueeze(0)
        return tensor.to(device=self.device, dtype=torch.bfloat16)

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal_array, expression):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant VisCoT RGB-T request rejected')
        original_encode = self.model.encode_images
        existed = 'encode_images' in self.model.__dict__
        saved_instance = self.model.__dict__.get('encode_images')
        handles = []
        try:
            with Image.open(rgb_path) as source:
                rgb_image = source.convert('RGB')
            width, height = rgb_image.size
            if (thermal_array.dtype != np.uint8 or thermal_array.shape != (height, width, 3)
                    or not np.array_equal(thermal_array[..., 0], thermal_array[..., 1])
                    or not np.array_equal(thermal_array[..., 0], thermal_array[..., 2])):
                raise ValueError('Expected original-size uint8 thermal channel repeated to RGB')
            thermal_image = Image.fromarray(thermal_array, mode='RGB')
            rgb_pixels = self.image_tensor(rgb_image)
            thermal_pixels = self.image_tensor(thermal_image)
            if rgb_pixels.shape != thermal_pixels.shape:
                raise ValueError('Native square-pad processor produced different RGB/T tensors')
            if torch.equal(rgb_pixels, thermal_pixels):
                raise ValueError('RGB and thermal processed pixels unexpectedly match')

            task_prompt, conversation = self.make_prompt(expression)
            full_prompt = conversation.get_prompt()
            input_ids = tokenizer_image_token(
                full_prompt, self.tokenizer, IMAGE_TOKEN_INDEX,
                return_tensors='pt').unsqueeze(0).to(self.device)
            image_positions = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0]
            if image_positions.numel() != 1:
                raise ValueError('The native LLaVA prompt must contain one image token')
            image_position = int(image_positions.item())
            audit = dict(rgb_vision_calls=0, thermal_vision_calls=0,
                         rgb_projector_calls=0, thermal_projector_calls=0,
                         fusion_calls=0, decoder_prefill_calls=0)
            state = {}

            def encode_images(_images):
                if audit['fusion_calls']:
                    raise RuntimeError('Unexpected repeated multimodal prefill')
                if not torch.equal(_images, rgb_pixels):
                    raise ValueError('Native LLaVA forward did not pass the expected RGB tensor')
                rgb_visual = self.vision_tower(rgb_pixels)
                audit['rgb_vision_calls'] += 1
                thermal_visual = self.vision_tower(thermal_pixels)
                audit['thermal_vision_calls'] += 1
                rgb_projected = self.projector(rgb_visual)
                audit['rgb_projector_calls'] += 1
                thermal_projected = self.projector(thermal_visual)
                audit['thermal_projector_calls'] += 1
                fused = raw_sum(rgb_projected, thermal_projected)
                state.update(rgb=rgb_projected, thermal=thermal_projected, fused=fused)
                audit.update(fusion_calls=1,
                             raw_sum_exact=torch.equal(fused, rgb_projected + thermal_projected),
                             projected_shape=list(fused.shape),
                             projected_dtype=str(fused.dtype),
                             selected_clip_layer=self.vision_tower.select_layer,
                             selected_clip_feature=self.vision_tower.select_feature,
                             projector_type=self.model.config.mm_projector_type)
                return fused

            def first_decoder(module, args, kwargs):
                hidden = args[0] if args else kwargs.get('hidden_states')
                if hidden is None or hidden.shape[1] <= image_position:
                    return
                if audit['decoder_prefill_calls']:
                    return
                before_ids = input_ids[0, :image_position]
                after_ids = input_ids[0, image_position + 1:]
                text_before = self.core.embed_tokens(before_ids).squeeze(0)
                text_after = self.core.embed_tokens(after_ids).squeeze(0)
                expected = torch.cat((text_before, state['fused'].squeeze(0), text_after), dim=0).unsqueeze(0)
                if hidden.shape != expected.shape or not torch.equal(hidden, expected):
                    raise ValueError('Projected RGB+T features did not reach the original first decoder layer')
                audit.update(decoder_prefill_calls=1, actual_decoder_inputs_exact=True,
                             native_text_embeddings_exact=True,
                             native_image_token_expansion=True,
                             decoder_prefill_tokens=int(hidden.shape[1]))

            self.model.encode_images = encode_images
            first_layer = self.core.layers[0]
            handles.append(first_layer.register_forward_pre_hook(first_decoder, with_kwargs=True))
            output_ids = self.model.generate(
                input_ids, images=rgb_pixels, do_sample=False, temperature=0,
                num_beams=1, max_new_tokens=128, use_cache=True)
            expected_calls = ('rgb_vision_calls', 'thermal_vision_calls',
                              'rgb_projector_calls', 'thermal_projector_calls',
                              'fusion_calls', 'decoder_prefill_calls')
            if any(audit.get(key) != 1 for key in expected_calls):
                raise RuntimeError(f'Unexpected visual/fusion/decoder counts: {audit}')
            text = self.tokenizer.batch_decode(
                output_ids[:, input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            stop = conversation.sep if conversation.sep_style != SeparatorStyle.TWO else conversation.sep2
            if stop and text.endswith(stop):
                text = text[:-len(stop)].strip()
            pred, padded = viscot_author_box(text, width, height)
            self.last_audit = audit
            return dict(width=width, height=height, prompt=task_prompt,
                        actual_chat_prompt=full_prompt, response=text,
                        response_token_ids=output_ids[0].cpu().tolist(),
                        output_tokens=int(output_ids.shape[1] - input_ids.shape[1]),
                        input_tokens=int(input_ids.shape[1]), pred_xyxy=pred,
                        scoring_pred_xyxy=padded,
                        fusion='A+B', fusion_audit=audit,
                        rgb_processed_shape=list(rgb_pixels.shape),
                        t_processed_shape=list(thermal_pixels.shape))
        finally:
            for handle in handles:
                handle.remove()
            if existed:
                self.model.encode_images = saved_instance
            else:
                self.model.__dict__.pop('encode_images', None)
            self.lock.release()
