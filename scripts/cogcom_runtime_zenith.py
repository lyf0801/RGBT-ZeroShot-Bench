"""Official CogCoM SAT model, image processor and chat generation; bbox interface."""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

PROMPT = 'Find the region in image that "{phrase}" describes.'


def parse_boxes(response, width, height):
    """Read the author's double-bracket/semicolon syntax, without GT selection."""
    groups = re.findall(r'\[\[(.*?)\]\]', response, flags=re.S)
    candidates, normalized = [], []
    first_error = 'no official double-bracket box'
    for group in groups:
        for text in group.split(';'):
            try:
                values = [float(part.strip()) for part in text.split(',')]
                if len(values) != 4 or not all(math.isfinite(v) for v in values):
                    raise ValueError('not four finite coordinates')
                if not all(0 <= v <= 1000 for v in values):
                    raise ValueError('coordinate outside official 0..1000 range')
                if values[2] <= values[0] or values[3] <= values[1]:
                    raise ValueError('nonpositive box extent')
                box = [values[0]*width/1000, values[1]*height/1000,
                       values[2]*width/1000, values[3]*height/1000]
                error = None
            except (ValueError, TypeError) as exc:
                values, box, error = None, None, str(exc)
            if not candidates:
                first_error = error
            candidates.append(box)
            normalized.append(values)
    return dict(pred_xyxy=candidates[0] if candidates else None,
                candidate_boxes=candidates, normalized_boxes=normalized,
                invalid_reason=first_error)


class Runtime:
    def __init__(self, checkpoint, device, root):
        import torch
        root = Path(root)
        official = root / 'vendor/CogCoM_zenith/cogcom'
        sys.path.insert(0, str(root / '.venvs/cogcom_zenith/runtime'))
        # The project also has a datasets/ package. SAT imports HF datasets
        # through its training utilities even for inference. Keep both intact.
        import datasets as hf_datasets
        if not hasattr(hf_datasets, 'load_dataset'):
            raise ImportError('Hugging Face datasets was shadowed by a project package')
        sys.path.insert(0, str(official))
        # Each evaluation worker is one independent, full SAT model replica.
        # The launcher gives it exactly one scheduler-assigned visible GPU.
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        from models.cogcom_model import CogCoMModel
        from utils import chat, get_image_processor, llama2_tokenizer, llama2_text_processor_inference
        from sat.arguments import set_random_seed
        from sat.mpu import get_model_parallel_world_size
        set_random_seed(2026)

        class VerifiedCogCoMModel(CogCoMModel):
            # SAT's official loader uses strict=False and only warns about
            # unexpected keys. Require every official tensor to match instead.
            def load_state_dict(self, state_dict, strict=True):
                result = super().load_state_dict(state_dict, strict=True)
                self.checkpoint_loading = dict(missing_keys=list(result.missing_keys),
                    unexpected_keys=list(result.unexpected_keys), tensor_count=len(state_dict))
                return result

        args = argparse.Namespace(deepspeed=None, local_rank=0, rank=0, world_size=1,
            model_parallel_size=1, mode='inference', skip_init=True,
            use_gpu_initialization=True, device=str(self.device), bf16=True, fp16=False, seed=2026)
        print('Loading official CogCoM SAT checkpoint (17B, BF16, full GPU replica)...', flush=True)
        started = time.perf_counter()
        self.model, model_args = VerifiedCogCoMModel.from_pretrained(str(checkpoint), args=args, url='local')
        self.model.eval().requires_grad_(False)
        # Nested SAT vision-model construction can reset the process RNG.
        # Restore the benchmark seed after all pretrained tensors are loaded.
        set_random_seed(2026)
        if get_model_parallel_world_size() != 1:
            raise ValueError('Expected one full model replica per evaluation worker')
        if not hasattr(self.model, 'checkpoint_loading'):
            raise ValueError('SAT did not actually load checkpoint tensors')
        self.tokenizer = llama2_tokenizer(str(root / 'checkpoints/cogcom-vicuna-tokenizer'), signal_type='chat')
        self.image_processor = get_image_processor(490)
        self.cross_image_processor = get_image_processor(model_args.cross_image_pix) if hasattr(model_args, 'cross_image_pix') else None
        self.text_processor = llama2_text_processor_inference(self.tokenizer, 2048,
            self.model.image_length, self.model, no_prompt=False, english=True)
        self.chat = chat
        self.loading = dict(model='official CogCoMModel; verification subclass only overrides strict state loading',
            loading_info=self.model.checkpoint_loading,
            dtype=str(next(self.model.parameters()).dtype),
            parameters=sum(p.numel() for p in self.model.parameters()),
            device=str(next(self.model.parameters()).device), cpu_offload=False,
            model_parallel_size=1, image_length=self.model.image_length,
            model_args=vars(model_args), load_seconds=time.perf_counter()-started)
        if self.loading['dtype'] != 'torch.bfloat16':
            raise ValueError(f"Wrong official --bf16 dtype: {self.loading['dtype']}")

    def __call__(self, path, phrase):
        import torch
        from PIL import Image
        with Image.open(path) as original:
            image = original.convert('RGB')
        width, height = image.size
        query = PROMPT.format(phrase=phrase)
        # Same new_prompt that official chat constructs for a fresh RGB image.
        prompt = self.text_processor.history_to_prompt(history=None, query=query)
        ids = self.text_processor(prompt)['input_ids']
        context_tokens = ids.shape[-1]
        if context_tokens >= 2048:
            return dict(response='', official_history=[], prompt=query,
                original_size=[width, height], vision_size=[490, 490], context_tokens=context_tokens,
                pred_xyxy=None, candidate_boxes=[], normalized_boxes=[],
                invalid_reason='official 2048 total-token context exceeded; no silent truncation')
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        vision_calls = []
        def record_official_processor(frame):
            processed = self.image_processor(frame)
            vision_calls.append(dict(source_size=list(frame.size),
                tensor_shape=list(processed['image'].shape)))
            return processed
        with torch.no_grad():
            response, history, cache_image = self.chat(str(path), self.model, self.text_processor,
                record_official_processor, self.cross_image_processor, query,
                history=None, image=image, max_length=2048, top_p=0.4, top_k=1,
                temperature=0.8, repetition_penalty=1.2,
                invalid_slices=self.text_processor.invalid_slices,
                no_prompt=False, add_preprompt=False, parse_result=False)
        torch.cuda.synchronize(self.device)
        result = parse_boxes(response, width, height)
        return dict(response=response, official_history=history, prompt=query,
            original_size=[width, height], vision_size=[490, 490],
            vision_calls=vision_calls,
            context_tokens=context_tokens, generation_seconds=time.perf_counter()-started,
            process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
            **result)
