"""Author REC selection adapted to the official HF LLMDet checkpoint.

Official helpers are AST-extracted unchanged, never import the MMDetection
training module. HF and MMDetection forward parity is not asserted.
"""
import ast
import hashlib
import re
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/LLMDet/mmdet/models/detectors/grounding_dino.py'
SOURCE_SHA = '42361f0f1b6fca50424ebeba28c42b1299dafc65bd3bae9db134fe265d68392a'
OFFICIAL_COMMIT = '53366243fba758ad3d7a042c0c1457dee91a02b2'


def official_helpers():
    data = SOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise RuntimeError('Official REC source changed; audit before resuming')
    names = {'get_rec_phrase', 'create_positive_map', 'create_positive_map_label_to_token'}
    nodes = [n for n in ast.parse(data).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise RuntimeError('Missing official REC helpers')
    namespace = {'re': re, 'torch': torch, 'Tensor': torch.Tensor}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace


def resize_official(image):
    """MMCV imrescale/Pillow FixScaleResize(800,1333), including rounding."""
    width, height = image.size
    scale = min(1333 / max(width, height), 800 / min(width, height))
    size = (int(width * scale + .5), int(height * scale + .5))
    return image.resize(size, Image.Resampling.BILINEAR)


def select_rec(logits, pred_boxes, positive_map, width, height, original_text):
    """Mirror head token-mean/top30/clamp and detector direction reordering."""
    if logits.ndim != 2 or pred_boxes.shape != (logits.shape[0], 4):
        raise ValueError('Unexpected query/box shape')
    if not torch.isfinite(pred_boxes).all():
        raise RuntimeError('Nonfinite predicted boxes')
    label_ids = sorted(positive_map)
    if not label_ids or any(not positive_map[k] for k in label_ids):
        raise ValueError('Official REC subject has no mapped tokens; do not invent fallback')
    probs = logits.sigmoid()
    cls_scores = torch.stack([probs[:, positive_map[k]].mean(-1) for k in label_ids], dim=-1)
    scores, flat_indices = cls_scores.flatten().topk(30)
    query_indices = flat_indices // len(label_ids)
    boxes = pred_boxes[query_indices]
    center, size = boxes[:, :2], boxes[:, 2:]
    boxes = torch.cat((center-size/2, center+size/2), dim=-1)
    # Clamp in normalized coordinates is equivalent to the author head's
    # clamp at resized image bounds followed by exact scale-factor inversion.
    boxes = boxes.clamp(0, 1) * boxes.new_tensor([width, height, width, height])
    bias = 0
    if 'left' in original_text:
        centers = (boxes[:, 2] + boxes[:, 0]) / 2 / width
        bias = bias + (1-centers)*.7 + 1
    if 'right' in original_text:
        centers = (boxes[:, 2] + boxes[:, 0]) / 2 / width
        bias = bias + centers*.7 + 1
    if 'top' in original_text or 'upper' in original_text:
        centers = (boxes[:, 3] + boxes[:, 1]) / 2 / height
        bias = bias + (1-centers)*.7 + 1
    if 'under' in original_text or 'bottom' in original_text:
        centers = (boxes[:, 3] + boxes[:, 1]) / 2 / height
        bias = bias + centers*.7 + 1
    final_scores, order = torch.sort(scores+bias, descending=True)
    boxes, query_indices, raw_scores = boxes[order], query_indices[order], scores[order]
    boxes_list = boxes.detach().cpu().tolist()
    return dict(pred_xyxy=boxes_list[0], score=float(final_scores[0]),
                candidate_boxes=boxes_list,
                candidate_scores=final_scores.detach().cpu().tolist(),
                subject_scores=raw_scores.detach().cpu().tolist(),
                candidate_query_ids=query_indices.detach().cpu().tolist())


class Runtime:
    def __init__(self, checkpoint, device):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.helpers = official_helpers()
        # Fail early if the author-required NLTK assets are missing.
        self.helpers['get_rec_phrase']('the man with an umbrella. ')
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        self.model, info = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(checkpoint), dtype=torch.float32, local_files_only=True,
            output_loading_info=True)
        bad = {k: info[k] for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
               if info.get(k)}
        if bad:
            raise RuntimeError(f'Non-exact checkpoint load: {bad}')
        self.model = self.model.to(device).eval()
        self.device = device
        self.max_tokens = self.model.config.max_text_len
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        print(f'LLMDet REC ready: FP32, subject token mean, top30, author spatial ranking; parameters={self.parameter_count}', flush=True)

    @torch.inference_mode()
    def __call__(self, image_path, expression):
        # Follow original caption punctuation/case; no invented REC prompt.
        original_text = str(expression)
        caption = original_text if original_text.endswith('.') else original_text + '. '
        spans, entities = self.helpers['get_rec_phrase'](caption)
        tokenized = self.processor.tokenizer([caption], padding='longest', return_tensors='pt')
        positive = self.helpers['create_positive_map'](tokenized, spans, self.max_tokens)
        mapping = self.helpers['create_positive_map_label_to_token'](positive, plus=1)
        text_inputs = {k: v[:, :self.max_tokens] for k, v in tokenized.items()}
        with Image.open(image_path) as stream:
            image = stream.convert('RGB')
        width, height = image.size
        resized = resize_official(image)
        # Image-only processor prevents HF text lowercasing/label merging.
        inputs = self.processor.image_processor(images=resized, do_resize=False, return_tensors='pt')
        inputs.update(text_inputs)
        inputs = inputs.to(self.device)
        outputs = self.model(**inputs)
        result = select_rec(outputs.logits[0], outputs.pred_boxes[0], mapping, width, height, original_text)
        result.update(rec_caption=caption, subject_entities=entities, subject_char_spans=spans,
                      subject_token_map=mapping, original_size=[width, height],
                      resized_size=list(resized.size), encoder_tensor_shape=list(inputs['pixel_values'].shape),
                      text_tokens_before_cap=int(tokenized.input_ids.shape[1]),
                      text_tokens_used=int(text_inputs['input_ids'].shape[1]))
        return result
