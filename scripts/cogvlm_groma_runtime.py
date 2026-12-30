"""Native CogVLM and Groma models with checkpoint and tokenizer verification."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
COGVLM_PROMPT = 'Can you point out {expression} in the image and provide the bounding boxes of their location?'
CHECKPOINTS = {'cogvlm': 'cogvlm-grounding-generalist', 'groma': 'groma-7b-finetune'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def groma_instructions():
    """Read the author's literal templates without importing CUDA/MMCV."""
    source = ROOT/'vendor/Groma/groma/data/datasets/refcoco_rec.py'
    for statement in ast.parse(source.read_text()).body:
        if isinstance(statement, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'INSTRUCTIONS' for x in statement.targets):
            values = ast.literal_eval(statement.value)
            if not isinstance(values, list) or len(values) != 6:
                raise ValueError('Author Groma instruction list changed; audit it before running')
            return values
    raise ValueError('Author Groma instruction list absent')


def checkpoint_identity(key):
    path = ROOT/'checkpoints'/CHECKPOINTS[key]
    manifest = json.loads((path/'integrity_verified.json').read_text())
    if key == 'cogvlm' and (manifest['repo'] != 'zai-org/cogvlm-grounding-generalist-hf' or
                           manifest['revision'] != 'f3440bb2344cf1fe226857042c5a1ea323a9a0fb' or len(manifest['sha256']) != 8):
        raise ValueError('Unexpected CogVLM official checkpoint identity')
    if key == 'groma' and (manifest['repo'] != 'FoundationVision/groma-7b-finetune' or
                          manifest['revision'] != '6614b2f0fd0fe509121b3420040d119a5d67e556'):
        raise ValueError('Unexpected Groma official checkpoint identity')
    bound = dict(manifest)
    bound['configuration_sha256'] = {p.name: sha256(p) for p in sorted(path.iterdir())
        if p.is_file() and p.suffix in ('.json', '.py') and p.name != 'integrity_verified.json'}
    if key == 'cogvlm':
        tokenizer = ROOT/'checkpoints/vicuna-7b-v1.5-tokenizer'
        bound['tokenizer_sha256'] = {p.name: sha256(p) for p in sorted(tokenizer.iterdir()) if p.is_file()}
    return bound


def verify_weights(key):
    identity = checkpoint_identity(key)
    path = ROOT/'checkpoints'/CHECKPOINTS[key]
    files = {path/name: digest for name, digest in identity['sha256'].items()}
    for file, digest in files.items():
        if sha256(file) != digest:
            raise ValueError(f'Checkpoint checksum mismatch: {file}')
    return identity


class CogVLM:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForCausalLM, LlamaTokenizer
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.tokenizer = LlamaTokenizer.from_pretrained(str(ROOT/'checkpoints/vicuna-7b-v1.5-tokenizer'), local_files_only=True)
        self.model, loading = AutoModelForCausalLM.from_pretrained(
            str(ROOT/'checkpoints'/CHECKPOINTS['cogvlm']), torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True, trust_remote_code=True, local_files_only=True, output_loading_info=True)
        for field in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
            if loading.get(field):
                raise ValueError(f'CogVLM loading mismatch: {field}: {loading[field]}')
        self.model.to(self.device).eval().requires_grad_(False)
        if self.model.config.vision_config['image_size'] != 490:
            raise ValueError('Official CogVLM grounding vision size changed')
        self.loading = {'class': type(self.model).__name__, 'dtype': str(next(self.model.parameters()).dtype),
                        'parameters': sum(p.numel() for p in self.model.parameters()), 'loading_info': loading}

    def __call__(self, image, expression, template_index=None):
        import torch
        width, height = image.size
        # Preserve the original expression, including case. No project lower().
        query = COGVLM_PROMPT.format(expression=expression)
        conversation = self.model.build_conversation_input_ids(
            self.tokenizer, query=query, history=[], images=[image], template_version='base')
        pixels = conversation['images'][0].to(self.device).to(torch.bfloat16)
        if list(pixels.shape) != [3, 490, 490]:
            raise ValueError(f'Unexpected official CogVLM vision tensor: {pixels.shape}')
        inputs = {name: conversation[name].unsqueeze(0).to(self.device) for name in ('input_ids', 'token_type_ids', 'attention_mask')}
        inputs['images'] = [[pixels]]
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        raw = self.tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
        fields = [list(map(int, x)) for x in re.findall(r'\[\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\]?', raw)]
        candidates = [[max(0., min(float(width if i % 2 == 0 else height), value*(width if i % 2 == 0 else height)/1000))
                       for i, value in enumerate(box)] for box in fields]
        return {'prompt': query, 'raw_answer': raw, 'normalized_boxes': fields,
                'candidate_boxes': candidates, 'pred_xyxy': candidates[0] if candidates else None,
                'processor_image_shape': list(pixels.shape), 'input_tokens': int(inputs['input_ids'].shape[1])}


class Groma:
    def __init__(self, device):
        import torch
        sys.path[:0] = [str(ROOT/'vendor/Groma'), str(ROOT/'vendor/Groma/mmcv')]
        from transformers import AutoTokenizer
        from groma.model.groma import GromaModel
        from groma.constants import DEFAULT_TOKENS
        from groma.data.conversation import conv_templates
        from groma.data.datasets.refcoco_rec import INSTRUCTIONS
        from mmdet.datasets.pipelines import Resize, Normalize, Pad
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(ROOT/'checkpoints'/CHECKPOINTS['groma']), use_fast=False, local_files_only=True)
        self.model = GromaModel.from_pretrained(str(ROOT/'checkpoints'/CHECKPOINTS['groma']), local_files_only=True).to(self.device).eval().requires_grad_(False)
        if any(p.is_meta for p in self.model.parameters()):
            raise ValueError('Unloaded Groma parameters')
        self.model.init_special_token_id(self.tokenizer)
        self.model.config.box_score_thres = 0.15
        self.tokens, self.conv, self.instructions = DEFAULT_TOKENS, conv_templates['llava'], INSTRUCTIONS
        if self.instructions != groma_instructions():
            raise ValueError('Imported Groma templates differ from pinned source')
        # Exact author test image transforms; GT-dependent filtering is omitted
        # because this benchmark includes every original referring expression.
        self.transforms = [Resize(img_scale=(448, 448), keep_ratio=False),
                           Normalize(mean=[.485*255, .456*255, .406*255],
                                     std=[.229*255, .224*255, .225*255], to_rgb=True),
                           Pad(size_divisor=448)]
        self.loading = {'class': type(self.model).__name__, 'dtype': str(next(self.model.parameters()).dtype),
                        'parameters': sum(p.numel() for p in self.model.parameters())}

    def __call__(self, image, expression, template_index=None):
        import numpy as np
        import torch
        width, height = image.size
        if not isinstance(template_index, int) or not 0 <= template_index < len(self.instructions):
            raise ValueError('Groma requires a preassigned author template index')
        tokens, conv = self.tokens, self.conv
        query = self.instructions[template_index].format(tokens['boe']+expression.strip()+tokens['eoe'])
        conversations = [(conv.roles[0], f"Here is an image with region crops from it. Image: {tokens['image']}. Regions: {tokens['region']}."),
                         (conv.roles[1], 'Thank you for the image! How can I assist you with it?'),
                         (conv.roles[0], query), (conv.roles[1], '')]
        prompt = conv.get_prompt(conversations)
        input_ids = self.tokenizer(prompt, return_tensors='pt', padding='longest',
                                   max_length=self.tokenizer.model_max_length, truncation=True).input_ids.to(self.device)
        bgr = np.asarray(image)[:, :, ::-1].copy()
        data = {'img': bgr, 'img_fields': ['img'], 'bbox_fields': [], 'mask_fields': [], 'seg_fields': [],
                'img_shape': bgr.shape, 'ori_shape': bgr.shape}
        for transform in self.transforms:
            data = transform(data)
        pixels = torch.from_numpy(np.ascontiguousarray(data['img'].transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        if list(pixels.shape) != [1, 3, 448, 448] or pixels.dtype != torch.float32:
            raise ValueError(f'Unexpected author Groma tensor: {pixels.shape}/{pixels.dtype}')
        with torch.inference_mode():
            generated = self.model.generate(input_ids, images=pixels, use_cache=True, do_sample=False,
                max_new_tokens=3, return_dict_in_generate=True, output_hidden_states=True,
                generation_config=self.model.generation_config)
        boxes = generated.hidden_states[0][-1]['pred_boxes'][0].detach().float().cpu().tolist()
        emitted = [int(token) for token in generated.sequences[0, input_ids.shape[1]:] if int(token) in self.model.box_idx_token_ids]
        selected = [self.model.box_idx_token_ids.index(token) for token in emitted
                    if self.model.box_idx_token_ids.index(token) < len(boxes)]
        candidates = []
        for index in selected:
            cx, cy, bw, bh = boxes[index]
            corners = [(cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height]
            candidates.append([max(0., min(float(width if i % 2 == 0 else height), value)) for i, value in enumerate(corners)])
        raw = self.tokenizer.decode(generated.sequences[0, input_ids.shape[1]:], skip_special_tokens=False)
        return {'prompt': prompt, 'task_prompt': query, 'template_index': template_index, 'raw_answer': raw,
                'all_predicted_boxes_cxcywh': boxes, 'emitted_box_tokens': emitted, 'selected_box_indices': selected,
                'candidate_boxes': candidates, 'pred_xyxy': candidates[0] if candidates else None,
                'processor_image_shape': list(pixels.shape), 'input_tokens': int(input_ids.shape[1])}
