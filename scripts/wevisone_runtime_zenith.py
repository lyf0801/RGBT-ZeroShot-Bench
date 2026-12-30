"""Official WeVisOne Transformers engine and single-instance REC instruction."""
import importlib.util
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/WeVisOneVL_zenith'


def official_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, SOURCE / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PARSER = official_module('wevisone_official_parser', 'evaluation/utils/parser.py')
PROMPTS = official_module('wevisone_official_prompts', 'evaluation/utils/prompt_builder.py')
PROMPT = PROMPTS.TMPL_REFERRING_SINGLE


def parse_boxes(text, width, height):
    parsed = PARSER.parse_prediction(text, width, height, pointing=False)
    boxes = [box for values in parsed.values() for box in values if len(box) == 4]
    # The single-target benchmark consumes the first box in the native parser's
    # output order. No GT, class matching, mask conversion or reranking.
    return dict(pred_xyxy=boxes[0] if boxes else None, candidate_boxes=boxes,
                official_parsed_prediction=parsed,
                parse_error=None if boxes else 'no_box_from_official_parser')


class Runtime:
    def __init__(self, checkpoint, device, root=None):
        import sys
        from safetensors import safe_open
        sys.path.insert(0, str(SOURCE))
        from wevisone_vl import WeVisOneVL
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        print('Loading official WeVisOne-VL-4B Transformers engine (BF16, SDPA)', flush=True)
        self.engine = WeVisOneVL(str(checkpoint), backend='transformers',
                                device=str(self.device), dtype='bfloat16')
        self.engine.model.requires_grad_(False)
        expected = self.engine.model.state_dict()
        with safe_open(str(Path(checkpoint) / 'model.safetensors'), framework='pt') as tensors:
            actual_keys = set(tensors.keys())
            missing = sorted(set(expected) - actual_keys)
            unexpected = sorted(actual_keys - set(expected))
            mismatched = [key for key in actual_keys & set(expected)
                          if list(expected[key].shape) != tensors.get_slice(key).get_shape()]
        if missing or unexpected or mismatched:
            raise RuntimeError(f'WeVisOne weight keys/shapes differ: {missing}, {unexpected}, {mismatched}')
        # Observe the inputs built by the unmodified official processor. The
        # wrapper returns the very same BatchFeature object to official code.
        original_inputs = self.engine._inputs
        self.observed_inputs = {}

        def observe(*args, **kwargs):
            inputs = original_inputs(*args, **kwargs)
            self.observed_inputs = dict(
                image_grid_thw=inputs['image_grid_thw'].tolist(),
                processor_tensor_shapes={key: list(value.shape) for key, value in inputs.items()
                                         if torch.is_tensor(value)},
                input_tokens=int(inputs.input_ids.shape[1]))
            return inputs

        self.engine._inputs = observe
        self.loading = dict(model_class=type(self.engine.model).__name__,
            missing_keys=missing, unexpected_keys=unexpected, mismatched_keys=mismatched,
            checked_weight_tensors=len(actual_keys), mask_decoder_strict_loading=True,
            parameter_count=sum(p.numel() for p in self.engine.model.parameters()),
            pixel_decoder_parameters=sum(p.numel() for p in self.engine.mask_decoder.parameters()),
            dtype=str(self.engine.model.dtype), attention=self.engine.model.config._attn_implementation,
            backend='official Transformers', min_pixels=self.engine.min_pixels,
            max_pixels=self.engine.max_pixels, quantization=False, cpu_offload=False,
            image_processor=self.engine.processor.image_processor.to_dict())

    def __call__(self, path, expression):
        with Image.open(path) as image_file:
            image = image_file.convert('RGB')
        width, height = image.size
        # Select the author's existing single-target REC template, as used by
        # RefCOCOg. The benchmark expression itself is never rewritten.
        prompt = PROMPTS.build_prompt('RefCOCOg_test', [expression], pointing=False)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            result = self.engine.predict(image, task='referring', query=expression,
                prompt=prompt, decode_matting=False, max_new_tokens=4096,
                temperature=0.0, repetition_penalty=1.05)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        return dict(**parse_boxes(result.response, width, height),
                    response=result.response, query=prompt, original_size=[width, height],
                    **self.observed_inputs, inference_seconds=elapsed,
                    process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                    process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
