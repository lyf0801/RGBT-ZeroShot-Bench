"""TreeVGR inference with the benchmark single-target user prompt."""
from pathlib import Path
from treevgr_rec_policy import (SYSTEM_PROMPT, GENERATION, PROCESSOR,
                                 task_prompt, parse_first_final_box)

class Runtime:
    def __init__(self, checkpoint, device):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), **PROCESSOR, local_files_only=True)
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2', low_cpu_mem_usage=True,
            device_map={'': str(self.device)}, local_files_only=True,
            output_loading_info=True)
        bad = {key: info.get(key) for key in
               ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
               if info.get(key)}
        if bad:
            raise RuntimeError('Checkpoint loading mismatch: '+str(bad))
        self.model = model.eval().requires_grad_(False)
        self.loading = dict(
            loading_info={k: sorted(v) if isinstance(v, set) else v for k, v in info.items()},
            image_processor=self.processor.image_processor.to_dict(),
            generation_config=model.generation_config.to_dict(),
            model_dtype=str(model.dtype), attention_implementation=model.config._attn_implementation,
            device_map={k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()})

    def __call__(self, path, expression, seed):
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        torch = self.torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        with Image.open(path) as im:
            width, height = im.size
        query = task_prompt(expression)
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]},
            {'role': 'user', 'content': [
                {'type': 'image', 'image': str(Path(path))},
                {'type': 'text', 'text': query}]}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True) + '<think>'
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=images, videos=videos,
                                padding=True, return_tensors='pt').to(self.device)
        grid = inputs['image_grid_thw'][0]
        patch = self.processor.image_processor.patch_size
        processed = [int(grid[2])*patch, int(grid[1])*patch]
        torch.cuda.synchronize(self.device)
        import time
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **GENERATION)
        torch.cuda.synchronize(self.device)
        generate_seconds = time.perf_counter()-start
        ids = generated[:, inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        parsed = parse_first_final_box(raw, width, height, *processed)
        return dict(**parsed, query=query, rendered_chat_prompt=prompt,
                    response=raw, original_size=[width, height],
                    processed_size=processed, output_tokens=int(ids.shape[1]),
                    generation_seconds=generate_seconds,
                    processor_tensor_shapes={k: list(v.shape) for k, v in inputs.items()
                                             if torch.is_tensor(v)})
