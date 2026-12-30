#!/usr/bin/env python3
"""Independently check OV2 raw answers, original pixels, cached rows and IoUs."""
import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image

from datasets.rgbt_grounding import split_path
from evaluate_youtuvl_zenith import gt_box, resolve_image
from rexseek_resume import atomic_json, read_rows


def independent_iou(a, b):
    if a is None:
        return 0.
    area = lambda v: max(0., v[2]-v[0]) * max(0., v[3]-v[1])
    inter = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = area(a) + area(b) - inter
    return inter / union if union else 0.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('smoke', type=Path)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split-root', type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    # Execute only the two official pure functions, without importing the HF
    # datasets package shadowed by this project's existing datasets module.
    import ast
    source = root / 'configs/references/onevision2/eval_lmms_eval__tasks__refcoco__utils_rec.py'
    tree = ast.parse(source.read_text())
    keep = ['refcoco_bbox_rec_doc_to_text', 'parse_float_sequence_within']
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in keep]
    official = {'re': re}
    exec(compile(tree, str(source), 'exec'), official)
    protocol = json.loads((a.smoke / 'protocol.json').read_text())
    metrics = json.loads((a.smoke / 'metrics.json').read_text())
    checks = []
    for ds_sp in protocol['annotations']:
        ds, sp = ds_sp.split('/')
        records = torch.load(split_path(a.split_root, ds, sp), weights_only=False, map_location='cpu')
        rows = read_rows(a.smoke / ds / f'{sp}_predictions.jsonl')
        assert len(rows) == min(len(records), protocol['limit'] or len(records))
        c50 = c70 = invalid = 0
        for index, row in enumerate(rows):
            rec = records[index]
            assert row['index'] == index and row['filename'] == rec[0]
            assert row['caption'] == str(rec[3]) and row['gt_xyxy'] == gt_box(rec)
            template = official[keep[0]]({'answer': str(rec[3])})
            assert row['query'] == template.replace(
                'All values are floating point numbers bounded between 0 and 1.',
                'All values are integers bounded between 0 and 1000.')
            # Independently convert round tuples to the official parser's
            # square syntax; do not call the implementation being audited.
            text = row['response'].replace('(', '[').replace(')', ']')
            values = official[keep[1]](text)
            valid = (all(0 <= v <= 1000 for v in values) and values[0] < values[2] and values[1] < values[3])
            with Image.open(resolve_image(a.data_root, rec[0])) as original:
                width, height = original.size
            assert row['original_size'] == [width, height]
            expected = [values[0]*width/1000, values[1]*height/1000,
                        values[2]*width/1000, values[3]*height/1000] if valid else None
            assert expected == row['pred_xyxy']
            iou = independent_iou(expected, gt_box(rec))
            assert abs(iou - row['iou']) < 2e-6
            assert 'pixel_values' in row['processor_tensor_shapes']
            grid = row['image_grid_thw'][0]
            assert grid[0] == 1
            assert row['processor_tensor_shapes']['pixel_values'] == [grid[0]*grid[1]*grid[2], 3*14*14]
            c50 += row['iou'] >= .5; c70 += row['iou'] >= .7; invalid += not valid
            checks.append(dict(dataset=ds, split=sp, index=index, valid=valid, iou=iou,
                original_size=row['original_size'], processed_size=[grid[2]*14, grid[1]*14],
                response=row['response'], output_tokens=row['output_tokens']))
        saved = metrics[ds][sp]
        assert (saved['n'], saved['correct50'], saved['correct70'], saved['invalid']) == (len(rows), c50, c70, invalid)
    atomic_json(a.smoke / 'native_output_audit.json', dict(status='passed',
        real_expressions=len(checks), valid=sum(c['valid'] for c in checks), checks=checks,
        official_rec_prompt_and_parser='framework comparison with disclosed unit/tuple adaptation passed',
        independent_coordinates_and_iou='passed', physical_gpu=1,
        claim='Smoke validates inference/plumbing, not full benchmark performance'))
    print(f'OV2 official REC prompt/parser, image grids and independent IoU passed: {len(checks)} expressions')


if __name__ == '__main__':
    main()
