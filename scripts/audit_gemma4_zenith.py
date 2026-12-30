"""Independent native-input, native-axis-order and float32 metric audit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from datasets.rgbt_grounding import split_path
from evaluate_youtuvl_zenith import gt_box, resolve_image
from gemma4_integrity_zenith import SPECS
from gemma4_runtime_zenith import PROMPT, CHAT
from rexseek_resume import atomic_json, read_rows

ROOT = Path(__file__).resolve().parents[1]


def independent_iou(pred, gt):
    if pred is None:
        return 0.
    p, g = np.asarray(pred, np.float32), np.asarray(gt, np.float32)
    wh = np.maximum(np.minimum(p[2:], g[2:]) - np.maximum(p[:2], g[:2]), 0)
    inter = np.prod(wh)
    union = np.prod(p[2:]-p[:2]) + np.prod(g[2:]-g[:2]) - inter
    return float(inter / union) if union > 0 else 0.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-key', choices=SPECS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split-root', type=Path, required=True)
    a = p.parse_args()
    processor = AutoProcessor.from_pretrained(ROOT / 'checkpoints' / SPECS[a.model_key]['directory'],
                                               local_files_only=True)
    protocol = json.loads((a.output / 'protocol.json').read_text())
    counts = dict(rows=0, valid=0, invalid=0, correct50=0, correct70=0)
    details = {}
    for ds in protocol['datasets']:
        for sp in protocol['splits']:
            records = torch.load(split_path(a.split_root, ds, sp), map_location='cpu', weights_only=False)
            rows = read_rows(a.output / ds / f'{sp}_predictions.jsonl')
            detail = dict(n=0, correct50=0, correct70=0, invalid=0)
            for row in rows:
                rec = records[row['index']]
                assert row['filename'] == rec[0] and row['caption'] == str(rec[3])
                assert row['gt_xyxy'] == gt_box(rec)
                with Image.open(resolve_image(a.data_root, rec[0])) as original:
                    image = original.convert('RGB')
                w, h = image.size
                assert row['original_size'] == [w, h] and [row['width'], row['height']] == [w, h]
                messages = [{'role': 'user', 'content': [
                    {'type': 'image', 'image': image},
                    {'type': 'text', 'text': PROMPT.format(expression=str(rec[3]))}]}]
                reference = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                          return_tensors='pt', **CHAT)
                assert row['processor_tensor_shapes'] == {k: list(v.shape) for k, v in reference.items() if torch.is_tensor(v)}
                assert row['image_token_count'] == int((reference['input_ids'] == processor.tokenizer.image_token_id).sum())
                decoded = processor.parse_response(row['response_with_special_tokens'])
                assert decoded == row['structured_response'] and decoded.get('content', '') == row['response']
                fields = row['raw_coordinate_fields']
                if row['pred_xyxy'] is not None:
                    y1, x1, y2, x2 = fields[0]
                    expected = [x1*w/1000, y1*h/1000, x2*w/1000, y2*h/1000]
                    assert row['pred_xyxy'] == expected
                    counts['valid'] += 1
                else:
                    counts['invalid'] += 1
                    detail['invalid'] += 1
                iou = independent_iou(row['pred_xyxy'], gt_box(rec))
                assert abs(row['iou'] - iou) < 2e-7
                counts['rows'] += 1; detail['n'] += 1
                for threshold, key in ((.5, 'correct50'), (.7, 'correct70')):
                    counts[key] += int(iou >= threshold); detail[key] += int(iou >= threshold)
            details[f'{ds}/{sp}'] = detail
    assert counts['rows'] > 0 and counts['valid'] > 0, 'No usable native direct boxes'
    result = dict(status='passed', counts=counts, details=details,
        original_rgb_and_official_processor=True, full_expressions_preserved=True,
        official_response_parser=True, yxyx_1000_mapped_once_to_original_xyxy=True,
        independent_float32_iou=True, smoke_is_not_full_benchmark=True)
    atomic_json(a.output / 'native_output_audit.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
