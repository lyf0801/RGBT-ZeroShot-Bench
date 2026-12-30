"""Artemis RGB efficiency adapter using the accepted single-image RGB path.

The model, processor, official prompt builder, generation options, and answer
decoding are delegated to the existing pinned Artemis runtime.  Only image
delivery changes from a path to the already-decoded equivalent PIL image so
the benchmark timer starts after image decoding; preprocessing parity is
checked before any measurement.
"""
import json
import math
import re

from PIL import Image
import torch

from artemis_runtime_zenith import Runtime as AcceptedRuntime


class Runtime:
    def __init__(self, checkpoint, device, root):
        self.accepted = AcceptedRuntime(checkpoint, device, root)
        self.model = self.accepted.model
        self.processor = self.accepted.processor
        self.device = self.accepted.device
        self.dtype = torch.bfloat16
        self._process_vision_info = None

    def _prepare(self, image, phrase):
        if self._process_vision_info is None:
            from qwen_vl_utils import process_vision_info
            self._process_vision_info = process_vision_info
        messages = [dict(role='user', content=[
            dict(type='image', image=image),
            dict(type='text', text=self.accepted.build_prompt(phrase, 'grounding')),
        ])]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        images, videos = self._process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos,
                                padding=True, return_tensors='pt')
        return inputs

    @staticmethod
    def _tensor_map(inputs):
        return {key: value for key, value in inputs.items()
                if isinstance(value, torch.Tensor)}

    def assert_path_image_parity(self, path, decoded_image, phrase):
        """Require byte-identical model tensors for path and predecoded PIL input."""
        path_inputs = self._prepare(str(path), phrase)
        decoded_inputs = self._prepare(decoded_image, phrase)
        path_tensors = self._tensor_map(path_inputs)
        decoded_tensors = self._tensor_map(decoded_inputs)
        if path_tensors.keys() != decoded_tensors.keys():
            raise ValueError('Artemis path/PIL processor tensor keys differ')
        for key in path_tensors:
            if not torch.equal(path_tensors[key], decoded_tensors[key]):
                raise ValueError(f'Artemis path/PIL input tensor differs: {key}')
        return {key: list(value.shape) for key, value in decoded_tensors.items()}

    def __call__(self, decoded_image, phrase):
        if not isinstance(decoded_image, Image.Image) or decoded_image.mode != 'RGB':
            raise TypeError('Expected an already-decoded RGB PIL image')
        width, height = decoded_image.size
        inputs = self._prepare(decoded_image, phrase)
        inputs = inputs.to(self.device, dtype=self.dtype)
        grid_h, grid_w = map(int, inputs.image_grid_thw[0][-2:].tolist())
        processed_h, processed_w = grid_h * 14, grid_w * 14
        with torch.inference_mode():
            output = self.model.generate(**inputs, use_cache=True,
                                         max_new_tokens=1024, do_sample=False)
        generated = output[:, inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode(
            generated, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)[0]
        answer = re.search(r'<answer>(.*?)</answer>', raw, re.S)
        boxes = []
        if answer:
            try:
                value = json.loads(answer.group(1))
                value = [value] if isinstance(value, dict) else value
                for item in value:
                    box = list(map(float, item['bbox']))
                    box = [box[0] * width / processed_w,
                           box[1] * height / processed_h,
                           box[2] * width / processed_w,
                           box[3] * height / processed_h]
                    if (all(math.isfinite(v) for v in box)
                            and 0 <= box[0] < box[2] <= width
                            and 0 <= box[1] < box[3] <= height):
                        boxes.append(box)
            except (ValueError, TypeError, KeyError):
                pass
        return dict(pred_xyxy=boxes[0] if boxes else None,
                    candidate_boxes=boxes, response=raw,
                    parse_error=None if boxes else 'invalid_final_answer',
                    processed_size=[processed_w, processed_h],
                    generated_tokens=int(generated.shape[-1]))
