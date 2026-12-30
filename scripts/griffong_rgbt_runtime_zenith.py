"""Frozen Griffon-G REC: native projected visual tokens RGB + T, one text stream."""
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vendor/Griffon'))
from griffon.model.builder import load_pretrained_model
from griffon.conversation import conv_templates, SeparatorStyle
from griffon.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from griffon.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria
from griffong_protocol import build_prompt, parse_response

REVISION = '4fc24e02543630cf275452657fef9d5efb1a49ed'
PROMPT = 'Can you point out {expression} in the image and provide the coordinates of its location?'

def raw_sum(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError('Paired native projected features must have equal shape/dtype/device')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Nonfinite native features')
    fused = a + b
    if not torch.isfinite(fused).all():
        raise ValueError('Nonfinite raw feature sum')
    return fused

class Runtime:
    def __init__(self, checkpoint, device='cuda:0'):
        self.device = device
        self.tokenizer, self.model, self.processor, _ = load_pretrained_model(
            str(checkpoint), None, 'Griffon-G-gemma2-27B', torch_dtype=torch.bfloat16,
            device_map=device, device='cuda')
        self.model.eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):
            raise RuntimeError('Unloaded checkpoint parameters')
        if getattr(self.model.config, 'image_token_reg', False):
            raise ValueError('Image-reg auxiliary branch requires a separate adaptation')
        self.resize = transforms.Resize((self.processor.size['shortest_edge'],)*2)
        self.original_encode = self.model.encode_images
        self.last_fusion_audit = {}
        self.capture = False
        self.captured = None

    def prepare(self, image, expression):
        # Exact current native REC path: square Resize, CLIP preprocess, FP16 then BF16.
        pixels = self.processor.preprocess(self.resize(image), return_tensors='pt')['pixel_values']
        pixels = pixels.half().to(self.device).to(dtype=torch.bfloat16, device=self.device, non_blocking=True)
        query = build_prompt(expression)
        if self.model.config.mm_use_im_start_end:
            query = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + query
        else:
            query = DEFAULT_IMAGE_TOKEN + '\n' + query
        conv = conv_templates['gemma_instruct'].copy()
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX,
                                    return_tensors='pt').unsqueeze(0).to(self.device)
        if (ids == IMAGE_TOKEN_INDEX).sum().item() != 1:
            raise ValueError('REC requires exactly one native image placeholder')
        stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        return pixels, ids, prompt, stop

    @torch.inference_mode()
    def generate(self, pixels, ids, stop):
        stopping = KeywordsStoppingCriteria([stop], self.tokenizer, ids)
        generated = self.model.generate(ids, images=pixels, num_beams=1, max_new_tokens=128,
            use_cache=True, stopping_criteria=[stopping], return_dict_in_generate=True, output_scores=True)
        response = self.tokenizer.batch_decode(generated.sequences, skip_special_tokens=True)[0].strip()
        return response, generated.sequences[0].cpu().tolist()

    @torch.inference_mode()
    def native(self, image, expression):
        pixels, ids, prompt, stop = self.prepare(image, expression)
        response, tokens = self.generate(pixels, ids, stop)
        return dict(query=build_prompt(expression), chat_prompt=prompt, response=response,
                    response_token_ids=tokens, **parse_response(response, *image.size))

    @torch.inference_mode()
    def __call__(self, image, thermal, expression):
        if thermal.dtype != np.uint8 or thermal.ndim != 3 or thermal.shape[2] != 3:
            raise ValueError('Thermal input must be stored uint8 channel repeated three times')
        if not (np.array_equal(thermal[...,0], thermal[...,1]) and np.array_equal(thermal[...,0], thermal[...,2])):
            raise ValueError('Thermal channels differ')
        if image.size != (thermal.shape[1], thermal.shape[0]):
            raise ValueError('Original paired image dimensions differ')
        rgb, ids, prompt, stop = self.prepare(image, expression)
        t_pixels, t_ids, t_prompt, _ = self.prepare(Image.fromarray(thermal), expression)
        if rgb.shape != t_pixels.shape or not torch.equal(ids, t_ids) or prompt != t_prompt:
            raise ValueError('Paired native processor/text geometry mismatch')
        audit = dict(rgb_encoder_calls=0, thermal_encoder_calls=0, fusion_calls=0,
                     language_prefill_calls=0, raw_sum_exact=False, language_image_slots_exact=False,
                     nonimage_slots_native=False, image_token_reg=False, region_branch_used=False)
        state = {}
        def encode(images):
            if audit['fusion_calls'] or not torch.equal(images, rgb):
                raise ValueError('Unexpected repeated/replaced native image input')
            a = self.original_encode(images); audit['rgb_encoder_calls'] += 1
            b = self.original_encode(t_pixels); audit['thermal_encoder_calls'] += 1
            fused = raw_sum(a,b)
            audit.update(fusion_calls=1, raw_sum_exact=torch.equal(fused,a+b),
                         feature_shape=list(fused.shape), feature_dtype=str(fused.dtype))
            state['fused'] = fused
            if self.capture:
                self.captured = dict(rgb=a.detach().cpu(), thermal=b.detach().cpu(), fused=fused.detach().cpu(),
                                     rgb_pixels=rgb.detach().cpu(), thermal_pixels=t_pixels.detach().cpu(),
                                     input_ids=ids.detach().cpu())
            return fused
        def language_pre(module, args, kwargs):
            embeds = kwargs.get('inputs_embeds')
            if embeds is None or embeds.shape[1] <= 1:
                return
            if audit['language_prefill_calls']:
                raise ValueError('Unexpected second language prefill')
            flat = ids[0]; at = (flat == IMAGE_TOKEN_INDEX).nonzero().item()
            text = module.embed_tokens(torch.cat((flat[:at], flat[at+1:])))
            fused = state['fused'][0].to(text.dtype)
            expected = torch.cat((text[:at], fused, text[at:]), dim=0)
            maximum = getattr(self.model.config, 'tokenizer_model_max_length', None)
            if maximum is not None:
                expected = expected[:maximum]
            if not torch.equal(embeds[0],expected):
                raise ValueError('Native language prefill does not contain raw summed visual and original text tokens')
            audit.update(language_prefill_calls=1, language_image_slots_exact=True, nonimage_slots_native=True,
                         language_sequence_length=embeds.shape[1], original_text_tokens=len(text),
                         visual_tokens_kept=max(0,min(len(fused),len(expected)-at)))
            if self.capture:
                self.captured['language_inputs_embeds'] = embeds.detach().cpu()
        hook = self.model.get_model().register_forward_pre_hook(language_pre, with_kwargs=True)
        self.model.encode_images = encode
        try:
            response, tokens = self.generate(rgb, ids, stop)
        finally:
            self.model.encode_images = self.original_encode
            hook.remove()
        if not (audit['fusion_calls'] == audit['language_prefill_calls'] == 1):
            raise ValueError('Native encoder/consumer checks did not run exactly once')
        self.last_fusion_audit = audit
        return dict(query=build_prompt(expression), chat_prompt=prompt, response=response,
                    response_token_ids=tokens, fusion_audit=audit, **parse_response(response,*image.size))
