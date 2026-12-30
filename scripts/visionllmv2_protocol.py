"""Bridge to official VisionLLMv2 REC preprocessing and postprocessing."""
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import List

import mmcv
import numpy as np
import torch
from PIL import Image
from visionllmv2.datasets.llava_data import preprocess, preprocess_multimodal
from visionllmv2.mm_utils import dynamic_preprocess
from visionllmv2.util.box_ops import box_cxcywh_to_xyxy

SOURCE = Path(__file__).resolve().parents[1] / 'vendor/VisionLLM/VisionLLMv2'


def official_postprocessor():
    # Import the exact function without pulling in the distributed mmdet test runner.
    path = SOURCE / 'visionllmv2/eval/eval_det.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'post_process_det_gdino')
    namespace = dict(torch=torch, List=List, box_cxcywh_to_xyxy=box_cxcywh_to_xyxy)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['post_process_det_gdino']


def prepare_inputs(path, phrase, tokenizer, processor, num_embs):
    # Same deterministic question/answer as RefCocoLlavaDataset(test_mode=True).
    question = '<image>\nWhere can we locate the ' + phrase + ' in the image?'
    emb = '[EMB]' + ''.join(f'[EMB{i}]' for i in range(2, num_embs + 1))
    conversations = [dict(from_='human', value=question),
                     dict(from_='gpt', value='Yes, it is [GRD]' + emb + '.')]
    conversations = [{'from': r['from_'], 'value': r['value']} for r in conversations]
    with Image.open(path) as source:
        rgb = source.convert('RGB')
    width, height = rgb.size
    tiles = dynamic_preprocess(rgb, image_size=336, max_num=4)
    images = torch.stack([processor.preprocess(tile, return_tensors='pt')['pixel_values'][0]
                          for tile in tiles])
    image_tokens = (336 // 14) ** 2 * len(tiles)
    data = preprocess(preprocess_multimodal([conversations]), tokenizer,
                      SimpleNamespace(version='v1', use_im_start_end=False),
                      has_image=True, image_token_len=image_tokens)
    # mmdet Resize(keep_ratio=True), Normalize(ImageNet), Pad(size_divisor=1).
    # PIL array is RGB already, so Normalize uses to_rgb=False rather than BGR swap.
    resized, scale = mmcv.imrescale(np.asarray(rgb), (1333, 800), return_scale=True)
    aug = mmcv.imnormalize(resized, np.array([.485, .456, .406], np.float32) * 255,
                          np.array([.229, .224, .225], np.float32) * 255, to_rgb=False)
    aug = torch.from_numpy(np.ascontiguousarray(aug.transpose(2, 0, 1)))
    meta = dict(task='grd', dataset_name='refcoco', id2index={0: 0},
                ori_shape=(height, width, 3), img_shape=(*resized.shape[:2], 3),
                pad_shape=(*resized.shape[:2], 3), filename=str(path),
                scale_factor=[resized.shape[1]/width, resized.shape[0]/height] * 2,
                expressions=phrase, conversations=conversations, flip=False)
    return dict(input_ids=data['input_ids'], attention_mask=data['input_ids'].ne(tokenizer.pad_token_id),
                images=[images], images_aug=[aug], img_metas=[meta]), dict(
                original_size=[width, height], llm_tiles=list(images.shape),
                detection_tensor=list(aug.shape), image_tokens=image_tokens, prompt=conversations)


def select_box(outputs, width, height, postprocess):
    # Exactly the official eval task='grd': num_classes=1, topk=1, threshold=0.
    result = postprocess(outputs, [(height, width, 3)], num_classes=1, topk=1)[0]
    raw_logits = outputs.gdino_outputs.logits[0, :, 0]
    probabilities = raw_logits.sigmoid()
    query = int(torch.topk(probabilities, 1).indices[0])
    logits = raw_logits.detach().float().cpu()
    boxes = outputs.gdino_outputs.pred_boxes[0].detach().float().cpu()
    pred = result['boxes'][0].detach().float().cpu().tolist() if len(result['boxes']) else None
    if pred is not None and (not all(np.isfinite(pred)) or pred[2] <= pred[0] or pred[3] <= pred[1]):
        pred = None
    return dict(pred_xyxy=pred, selected_query=query,
                selected_score=float(result['scores'][0]) if len(result['scores']) else None,
                selected_box_cxcywh=boxes[query].tolist(), query_logits=logits.tolist(),
                query_probabilities=probabilities.detach().float().cpu().tolist())
