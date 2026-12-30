"""Original UPN and ChatRex runtime with durable text-independent proposals."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

from chatrex_protocol import build_prompt
from rexseek_resume import atomic_json

ROOT = Path(__file__).resolve().parents[1]


def load_upn(device='cuda:0'):
    sys.path.insert(0, str(ROOT/'vendor/ChatRex'))
    from mmengine import Config
    from chatrex.upn import build_architecture, UPNWrapper
    cfg = Config.fromfile(str(ROOT/'vendor/ChatRex/chatrex/upn/configs/upn_large.py')).model
    model = build_architecture(cfg)
    state = torch.load(ROOT/'checkpoints/upn-large/upn_large.pth',map_location='cpu',weights_only=False)['model']
    info = model.load_state_dict(state,strict=False)
    if info.missing_keys or info.unexpected_keys:
        raise RuntimeError(f'UPN state mismatch: {info}')
    # Keep official inference/transform/postprocess/filter methods. Bypass only
    # the wrapper constructor to enforce complete loading before GPU transfer.
    wrapper = UPNWrapper.__new__(UPNWrapper)
    wrapper.model = model.eval().to(device)
    return wrapper


class ChatRexRuntime:
    def __init__(self, checkpoint, output, device):
        if device not in ('cuda', 'cuda:0'):
            raise ValueError('Official UPN wrapper uses logical cuda:0; select the physical GPU with CUDA_VISIBLE_DEVICES')
        self.device, self.output = device, output
        self.upn = load_upn(device)
        self.processor = AutoProcessor.from_pretrained(checkpoint,trust_remote_code=True,local_files_only=True)
        # Match tests/test_chatrex_detection.py: default FP32 weight loading,
        # followed by BF16 autocast for ChatRex inference. UPN stays FP32.
        self.model, loading = AutoModelForCausalLM.from_pretrained(checkpoint,
            trust_remote_code=True,use_safetensors=True,local_files_only=True,
            output_loading_info=True)
        if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError(f'ChatRex checkpoint mismatch: {loading}')
        if any(p.is_meta for p in self.model.parameters()):
            raise RuntimeError('Unresolved model parameters')
        self.model.eval().to(device)
        tok = self.processor.tokenizer
        self.generation = GenerationConfig(max_new_tokens=512,do_sample=False,
            eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        atomic_json(output/'model_runtime.json',dict(
            parameter_count=sum(p.numel() for p in self.model.parameters()),
            weight_dtype=str(next(self.model.parameters()).dtype),loading_info=loading,
            inference_autocast='bfloat16', upn_dtype=str(next(self.upn.model.parameters()).dtype),
            generation_config=self.generation.to_dict(),
            image_processor=self.processor.image_processor.to_dict(),
            single_box_mapping='tight union of model-selected proposals, same as RexSeek'))

    def proposals(self, image, filename, source_path):
        key = hashlib.sha256(filename.encode()).hexdigest()
        cache = self.output/'proposal_cache'/f'{key}.json'
        stat = source_path.stat()
        identity = dict(filename=filename,width=image.width,height=image.height,
                        image_size_bytes=stat.st_size,image_mtime_ns=stat.st_mtime_ns)
        if cache.exists():
            saved = json.loads(cache.read_text())
            if any(saved.get(k) != v for k,v in identity.items()):
                raise ValueError(f'Proposal cache image identity mismatch: {filename}')
            return saved['boxes'], saved['scores']
        with torch.inference_mode():
            native = self.upn.inference(image,prompt_type='fine_grained_prompt')
            filtered = self.upn.filter(native,min_score=.3,nms_value=.8)
        boxes = filtered['original_xyxy_boxes'][0] if filtered['original_xyxy_boxes'] else []
        scores = filtered['scores'][0] if filtered['scores'] else []
        # Native UPN rounds NumPy float32 scores but leaves them as NumPy
        # scalars. Convert their types for JSON without rounding again or
        # changing proposal values/order.
        scores = [float(score) for score in scores]
        cache.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(cache,dict(**identity,boxes=boxes,scores=scores))
        return boxes,scores

    def __call__(self, image, filename, expression, source_path):
        boxes,scores = self.proposals(image,filename,source_path)
        if not boxes:
            return dict(response='',candidate_boxes=boxes,candidate_scores=scores,
                        input_shapes={},skip_reason='No UPN proposal above official threshold')
        inputs = self.processor.process(image=image,question=build_prompt(expression),bbox=boxes)
        shapes = {k:list(v.shape) for k,v in inputs.items()}
        inputs = {k:v.to(self.device) for k,v in inputs.items()}
        # Native generate prints its token tensor for every image. Capture
        # this debugging print; retain the complete returned answer in JSONL.
        with torch.inference_mode(), torch.autocast(device_type='cuda',dtype=torch.bfloat16), contextlib.redirect_stdout(io.StringIO()):
            response = self.model.generate(inputs,gen_config=self.generation,tokenizer=self.processor.tokenizer)
        return dict(response=response,candidate_boxes=boxes,candidate_scores=scores,
                    input_shapes=shapes,skip_reason=None)
