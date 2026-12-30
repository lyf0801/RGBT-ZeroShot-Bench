"""Pinned DeepSeek-VL2 official RGB grounding inference helpers."""
import ast
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_COMMIT = 'ef9f91e2b6426536b83294c11742c27be66361b1'
WEIGHT_REVISION = 'f363772d1c47f4239dd844015b4bd53beb87951b'


def repo_digest():
    h = hashlib.sha256()
    for path in sorted((ROOT/'vendor/DeepSeek-VL2').rglob('*.py')):
        h.update(path.relative_to(ROOT).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def parse_grounded_box(answer, width, height, phrase):
    """Parse the official <|ref|>/<|det|> output and map 0..999 to source pixels."""
    labels = re.findall(r'<\|ref\|>(.*?)<\|/ref\|>', answer, flags=re.S)
    detections = re.findall(r'<\|det\|>(.*?)<\|/det\|>', answer, flags=re.S)
    if len(labels) != len(detections):
        return None
    # The official parser associates ref/det pairs, without requiring the
    # generated label to reproduce the input expression verbatim. This is a
    # single-expression task: choose the first valid pair in generation order.
    for label, text in zip(labels, detections):
        try:
            boxes = ast.literal_eval(text.strip())
        except (ValueError, SyntaxError):
            continue
        if not isinstance(boxes, (list, tuple)):
            continue
        for box in boxes:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                coords = [float(x) for x in box]
            except (TypeError, ValueError):
                continue
            if not all(map(__import__('math').isfinite, coords)):
                continue
            x1, y1, x2, y2 = coords
            # Official parse_ref_bbox uses int(coord / 999 * source dimension).
            pred = [int(x1/999*width), int(y1/999*height),
                    int(x2/999*width), int(y2/999*height)]
            if pred[2] > pred[0] and pred[3] > pred[1]:
                return pred
    return None


class DeepSeekVL2Runtime:
    def __init__(self, model_path, device):
        import collections
        import collections.abc
        import sys
        import types
        import torch
        from transformers import AutoModelForCausalLM
        # The upstream attrdict dependency imports collections.Mapping, removed in Python 3.10.
        for name in ('Mapping','MutableMapping','Sequence'):
            if not hasattr(collections,name):
                setattr(collections,name,getattr(collections.abc,name))
        # Keep the official attention math while using the installed PyTorch SDPA kernel.
        # The available xFormers wheel targets Torch 2.4, while this isolated environment
        # intentionally reuses the host Torch 2.3.1 CUDA runtime.
        xf = types.ModuleType('xformers'); xf.__path__=[]
        ops = types.ModuleType('xformers.ops')
        def memory_efficient_attention(q,k,v,p=0.0,**kwargs):
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1,2), k.transpose(1,2), v.transpose(1,2),
                dropout_p=p).transpose(1,2)
        ops.memory_efficient_attention=memory_efficient_attention
        xf.ops=ops
        sys.modules['xformers']=xf; sys.modules['xformers.ops']=ops
        sys.path.insert(0, str(ROOT/'vendor/DeepSeek-VL2'))
        # Register the official config/model classes before Transformers resolves the checkpoint.
        from deepseek_vl2.models import DeepseekVLV2ForCausalLM, DeepseekVLV2Processor
        self.processor = DeepseekVLV2Processor.from_pretrained(str(model_path))
        self.tokenizer = self.processor.tokenizer
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.model, info = AutoModelForCausalLM.from_pretrained(
            str(model_path), trust_remote_code=True, output_loading_info=True,
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        if not isinstance(self.model, DeepseekVLV2ForCausalLM):
            raise TypeError(f'Unexpected architecture: {type(self.model)}')
        errors = {key: info.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs') if info.get(key)}
        if errors:
            raise ValueError(f'Checkpoint loading mismatch: {errors}')
        # Follow the official serving loader: load BF16 parameters, then move
        # device only. Casting the entire module also casts RoPE inv_freq to
        # BF16; upstream builds position indices in that buffer's dtype.
        self.model = self.model.to(device=self.device).eval()
        for layer in self.model.language.model.layers:
            rotary = layer.self_attn.rotary_emb
            if rotary.inv_freq.dtype != torch.float32:
                raise RuntimeError('RoPE inv_freq must stay FP32: a module-wide BF16 cast corrupts position encoding')
        print('Checkpoint loaded: no missing/unexpected/mismatched keys', flush=True)

    def __call__(self, image_path, phrase):
        import torch
        conversation = [
            {'role':'<|User|>', 'content':f'<image>\n<|ref|>{phrase}<|/ref|>.', 'images':[str(image_path)]},
            {'role':'<|Assistant|>', 'content':''},
        ]
        from deepseek_vl2.utils.io import load_pil_images
        images = load_pil_images(conversation)
        inputs = self.processor(conversations=conversation, images=images,
                                force_batchify=True, system_prompt='').to(self.device)
        with torch.inference_mode():
            embeds = self.model.prepare_inputs_embeds(**inputs)
            tokens = self.model.language.generate(
                inputs_embeds=embeds, attention_mask=inputs.attention_mask,
                pad_token_id=self.tokenizer.eos_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=512, do_sample=False, use_cache=True)
        answer = self.tokenizer.decode(tokens[0].detach().cpu().tolist(), skip_special_tokens=False)
        width, height = images[0].size
        return answer, parse_grounded_box(answer, width, height, phrase), width, height
