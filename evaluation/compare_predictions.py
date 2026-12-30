"""Compare a fresh native inference run with the released boxes and IoUs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from metrics import DATASETS, MODES, ROOT, SPLITS, require


def box(row):
    for key in ('pred_xyxy', 'bbox_pred'):
        if key in row:
            return row[key]
    parsed = row.get('parsed')
    require(isinstance(parsed, dict) and 'pred_xyxy' in parsed, 'Missing predicted box field')
    return parsed['pred_xyxy']


def compare(path, reference, record, count):
    n = int(record['records'])
    require(0 < count <= n, f'Expected a count between 1 and {n}')
    require(not path.samefile(reference), 'Supply fresh output, not the reference file itself')
    data = reference.read_bytes()
    require(hashlib.sha256(data).hexdigest() == record['sha256'], f'Checksum mismatch {reference}')
    expected = {}
    for line in data.splitlines():
        row = json.loads(line)
        idx = row['index']
        require(type(idx) is int and 0 <= idx < n and idx not in expected, 'Invalid reference index')
        expected[idx] = row
    require(len(expected) == n, 'Incomplete reference')
    seen, changed = set(), []
    both_null = 0
    with path.open('rb') as stream:
        for line in stream:
            row = json.loads(line)
            idx = row.get('index', row.get('img_id'))
            require(type(idx) is int and 0 <= idx < count and idx not in seen,
                    f'Unexpected or duplicate result index {idx!r}')
            seen.add(idx)
            ref = expected[idx]
            predicted = box(row)
            require(predicted is None or (isinstance(predicted, list) and len(predicted) == 4 and
                    all(type(v) in (float, int) and math.isfinite(v) for v in predicted)),
                    f'Invalid box at {idx}')
            same_box = predicted == ref['pred_xyxy']
            both_null += same_box and predicted is None
            iou = row.get('iou')
            require(type(iou) in (int, float) and math.isfinite(iou), f'Missing or invalid IoU at {idx}')
            if not same_box or iou != ref['iou']:
                changed.append(dict(index=idx, box_changed=not same_box, iou_changed=iou != ref['iou'],
                                    acc50_changed=(iou >= .5) != (ref['iou'] >= .5),
                                    acc70_changed=(iou >= .7) != (ref['iou'] >= .7)))
    require(len(seen) == count, f'Expected indices 0 through {count - 1}, got {len(seen)} rows')
    return dict(records=count, both_null=both_null, differences=len(changed), first_differences=changed[:10])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--modality', choices=MODES, required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, default=ROOT/'artifacts')
    parser.add_argument('--count', type=int, help='Require exactly the first N indices. Defaults to the full split.')
    args = parser.parse_args()
    with (ROOT/'results/predictions.csv').open() as f:
        matches = [r for r in csv.DictReader(f) if r['slug'] == args.model and
                   r['modality'] == args.modality and r['dataset'] == args.dataset and r['split'] == args.split]
    if len(matches) != 1:
        parser.error('Expected one reference entry. Check the model ID with python run.py --list.')
    record = matches[0]
    count = int(record['records']) if args.count is None else args.count
    result = compare(args.input, args.artifacts/record['path'], record, count)
    print(json.dumps(result))
    if result['differences']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
