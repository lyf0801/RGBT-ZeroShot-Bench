#!/usr/bin/env python3
"""Independently verify Vision-R1 RGB-T rows, including nested parsed boxes."""
import argparse
import json
import struct
from pathlib import Path


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1)*max(0.0, y2-y1)
    area_a = max(0.0, a[2]-a[0])*max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0])*max(0.0, b[3]-b[1])
    return inter/max(area_a+area_b-inter, 1e-8)


def float32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def box_iou_float32(a, b):
    """Mirror the evaluator's CPU float32 operations without torch or numpy."""
    a, b = [float32(v) for v in a], [float32(v) for v in b]
    lo = [max(a[i], b[i]) for i in range(2)]
    hi = [min(a[i+2], b[i+2]) for i in range(2)]
    inter = float32(max(0., float32(hi[0]-lo[0]))*max(0., float32(hi[1]-lo[1])))
    areas = [float32(max(0., float32(v[2]-v[0]))*max(0., float32(v[3]-v[1]))) for v in (a, b)]
    union = max(float32(float32(areas[0]+areas[1])-inter), float32(1e-8))
    return float32(inter/union)


def prediction_box(row):
    """Read the predicted box from the supported saved-row schemas.

    Most evaluators store ``pred_xyxy`` at the row top level. Vision-R1 stores
    the same value inside its structured parser result as
    ``parsed.pred_xyxy``. Keep top-level precedence for existing formats and
    distinguish a legitimate null box from an absent field.
    """
    if 'pred_xyxy' in row:
        return row['pred_xyxy']
    parsed = row.get('parsed')
    if isinstance(parsed, dict) and 'pred_xyxy' in parsed:
        return parsed['pred_xyxy']
    raise KeyError("prediction box missing: expected 'pred_xyxy' or 'parsed.pred_xyxy'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    metrics_path = args.run_dir/'metrics.json'
    metrics = json.loads(metrics_path.read_text())
    checks = []
    for dataset, splits in metrics.items():
        for split, result in splits.items():
            path = args.run_dir/dataset/f'{split}_predictions.jsonl'
            rows = [json.loads(line) for line in path.open() if line.strip()]
            correct50 = correct70 = invalid = 0
            boundary_cases = []
            for row in rows:
                pred, gt = prediction_box(row), row['gt_xyxy']
                if pred is None:
                    invalid += 1
                    iou = 0.0
                else:
                    iou = box_iou_float32(pred, gt)
                    double_iou = box_iou(pred, gt)
                    if any((iou >= t) != (double_iou >= t) for t in (.5, .7)):
                        boundary_cases.append(dict(index=row['index'], float32_iou=iou, float64_iou=double_iou))
                    correct50 += int(iou >= .5)
                    correct70 += int(iou >= .7)
                if abs(iou-float(row['iou'])) > 1e-5:
                    raise AssertionError(f'Per-row IoU mismatch at {path}:{row["index"]}')
            observed = (len(rows), correct50, correct70, invalid)
            recorded = (result['n'], result['correct50'], result['correct70'], result['invalid'])
            if observed != recorded:
                raise AssertionError(f'Metric count mismatch for {dataset}/{split}: {observed} != {recorded}')
            for key, count in (('acc50', correct50), ('acc70', correct70)):
                expected = count/max(len(rows), 1)
                if abs(expected-float(result[key])) > 1e-9:
                    raise AssertionError(f'{key} mismatch for {dataset}/{split}')
            checks.append(dict(dataset=dataset, split=split, n=len(rows),
                               acc50=correct50/max(len(rows), 1),
                               acc70=correct70/max(len(rows), 1), invalid=invalid,
                               checked_file=str(path), numeric_boundary_cases=boundary_cases))
    report = dict(run_dir=str(args.run_dir), checks=checks, status='passed',
                  arithmetic='independent IEEE float32 recount matching evaluator; float64 threshold discrepancies recorded')
    (args.run_dir/'independent_verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
