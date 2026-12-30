"""Score a single prediction file, or verify the released results on CPU."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from itertools import product
import math
import re
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('val', 'test', 'testA', 'testB', 'testC')
DATASETS = ('rgbtvg_flir', 'rgbtvg_m3fd', 'rgbtvg_mfad')
MODES = ('RGB', 'T', 'RGBT')
GROUPS = {
    'scene': 'UB SU RR HW RS ID PL IT TN BG CP MK WF'.split(),
    'weather': 'FY RY SY CY'.split(),
    'illumination': 'VL WL NL SL'.split(),
    'obj_size': ['NS', 'SS'],
    'occlusion': ['PO', 'HO'],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def annotation_root(directory):
    """Use the archive layout first. Never mix splits from different roots."""
    if any((directory / ds).is_dir() for ds in DATASETS):
        return directory
    # Compatibility with existing local installations.
    for name in ('ref_data_annotations', 'ref_data_annations', 'ref_data_shuffled'):
        candidate = directory / name
        if any((candidate / ds).is_dir() for ds in DATASETS):
            return candidate
    raise FileNotFoundError(
        f'No dataset annotations in {directory}. Extract the ann_*.tar files '
        'there or specify the directory containing the rgbtvg_* folders.')


def pct(k, n):
    return str((Decimal(100 * k) / n).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)) if n else ''


class AnnotationReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f'Unexpected class {module}.{name} in annotations')


@lru_cache(maxsize=128)
def annotations(path):
    with zipfile.ZipFile(path) as z:
        name, = (p for p in z.namelist() if p.endswith('/data.pkl'))
        return AnnotationReader(io.BytesIO(z.read(name))).load()


def identity(row):
    return row[0], tuple(row[2]), row[3]


@lru_cache(maxsize=3)
def subsets(directory, dataset):
    folder = directory / dataset
    records = annotations(folder / f'{dataset}_test.pth')
    by_id = {identity(r): i for i, r in enumerate(records)}
    require(len(by_id) == len(records), 'Ambiguous test identifiers')
    result = {}
    for category, codes in GROUPS.items():
        for code in codes:
            suffix = 'VWL' if code == 'VL' else code
            p = folder / category / f'{dataset}_test_{suffix}.pth'
            ids = [by_id[identity(r)] for r in annotations(p)] if p.is_file() else []
            expected = []
            for i, r in enumerate(records):
                labels = (GROUPS['scene'][r[7]], GROUPS['weather'][r[8]],
                          GROUPS['illumination'][r[4]-1], {'small':'SS','normal':'NS'}[r[5]],
                          {0:None,1:'PO',2:'HO'}[r[9]])
                if code in labels:
                    expected.append(i)
            require(sorted(ids) == expected, f'Missing or inconsistent subset {p}')
            result[category, code] = np.asarray(ids, dtype=int)
    return result


def iou(pred, gt, precision):
    dtype = {32: np.float32, 64: np.float64}[precision]
    a, b = (np.asarray(boxes, dtype=dtype) for boxes in (pred, gt))
    require(a.shape == b.shape and a.shape[1:] == (4,), 'Expected XYXY boxes')
    require(np.isfinite(a).all() and np.isfinite(b).all(), 'Non-finite box')
    overlap = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) -
                         np.maximum(a[:, :2], b[:, :2])).prod(axis=1)
    areas = [np.maximum(0, x[:, 2:] - x[:, :2]).prod(axis=1) for x in (a, b)]
    return (overlap / np.maximum(areas[0] + areas[1] - overlap, 1e-8)).astype(np.float64)


def score(path, n, records=None, precision=32, digest=None):
    raw = path.read_bytes()
    if digest:
        require(hashlib.sha256(raw).hexdigest() == digest, f'Checksum mismatch {path}')
    indexed = [None] * n
    for line in raw.splitlines():
        r = json.loads(line)
        require(isinstance(r, dict), f'Expected a JSON object in {path}')
        idx = r.get('index', r.get('img_id'))
        require(type(idx) is int and 0 <= idx < n and indexed[idx] is None,
                f'Duplicate or invalid index {idx} in {path}')
        indexed[idx] = r
    require(n and None not in indexed, f'Incomplete stream {path}')
    if records is None:
        scores = np.array([float(r['iou']) for r in indexed])
        require(np.all((scores >= 0) & (scores <= 1.000001)), f'Invalid IoU {path}')
        return scores
    require(len(records) == n, f'Annotation count mismatch {path}')
    predictions, targets = [], []
    for row, ann in zip(indexed, records):
        require(row.get('filename', ann[0]) == ann[0], f'Image mismatch {path}')
        x, y, w, h = map(float, ann[2])
        parsed = row.get('parsed')
        parsed = parsed if isinstance(parsed, dict) else {}
        box = row.get('pred_xyxy', row.get('bbox_pred', parsed.get('pred_xyxy')))
        require(any(key in row for key in ('pred_xyxy', 'bbox_pred')) or
                'pred_xyxy' in parsed, 'Missing box field')
        for coords in (box, row.get('scoring_pred_xyxy')):
            require(coords is None or (isinstance(coords, list) and len(coords)==4 and
                    all(type(v) in (int, float) and math.isfinite(v) for v in coords)),
                    f'Expected four finite coordinates or null at index {len(predictions)} in {path}')
        if 'scoring_pred_xyxy' in row:
            require(all(type(row.get(k)) is int and row[k] == ann[1][k] for k in ('width','height')),
                    f'Incorrect image dimensions at index {len(predictions)} in {path}')
            # VisCoT records the exact coordinates used before undoing square padding.
            side = max(row['width'], row['height'])
            dx, dy = (side-row['width'])//2, (side-row['height'])//2
            x, y = x+dx, y+dy
            padded = row['scoring_pred_xyxy']
            if box is not None:
                require(padded is not None and np.allclose(np.array(box)+[dx,dy,dx,dy],
                        padded, atol=1e-7, rtol=0), 'Inconsistent padded box')
            else:
                require(padded is None, 'Inconsistent null box')
            box = padded
        predictions.append([0]*4 if box is None else box)
        targets.append([x, y, x+w, y+h])
    with np.errstate(over='raise', invalid='raise'):
        scores = iou(predictions, targets, precision)
    require(np.isfinite(scores).all(), f'Non-finite IoU in {path}')
    if digest:
        saved = np.array([float(r['iou']) for r in indexed])
        require(np.allclose(scores, saved, rtol=0, atol=1e-6) and all(
                np.array_equal(scores >= t, saved >= t) for t in (.5, .7)), f'IoU mismatch {path}')
    return scores


def load_tables(root=ROOT):
    """Check completeness, names and displayed percentages before filtering."""
    registry = set(json.loads((root/'configs/launchers.json').read_text()))
    models = json.loads((root/'configs/model_assets.json').read_text())['models']
    require(len(registry) == 76 and registry == models.keys(), 'Unexpected method registry')
    def read(name):
        with (root/'results'/name).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))

    rows = read('predictions.csv')
    missing = set(product(registry, MODES, DATASETS, SPLITS))
    streams = {}
    counts = {}
    for row in rows:
        key = slug, mode, ds, split = tuple(row[k] for k in ('slug','modality','dataset','split'))
        require(key in missing, f'Duplicate or unknown prediction stream {key}')
        missing.remove(key)
        path = f'predictions/custom_official_{mode.lower()}/{slug}/full/{ds}/{split}_predictions.jsonl'
        require(row['path'] == path and re.fullmatch('[a-f0-9]{64}', row['sha256']), f'Invalid file for {key}')
        require(row['method'] == models[slug]['name'] and row['precision'] in ('32','64'), f'Invalid metadata for {key}')
        n = int(row['records'])
        require(0 <= int(row['correct70']) <= int(row['correct50']) <= n and n > 0, f'Invalid counts for {key}')
        require(counts.setdefault((ds,split), n) == n, f'Split size mismatch for {key}')
        streams[key] = row
    require(not missing, f'Missing {len(missing)} prediction streams')

    for mode, name in zip(MODES, ('rgb.csv','thermal.csv','rgbt.csv')):
        missing = {k for k in streams if k[1] == mode}
        for row in read(name):
            key = row['slug'], mode, row['dataset'], row['split']
            require(key in missing, f'Duplicate or unexpected result in {name} for {key}')
            missing.remove(key)
            for field in ('method', 'records', 'correct50', 'correct70'):
                require(row[field] == streams[key][field], f'{name} {field} mismatch for {key}')
            for t in ('50','70'):
                expected = pct(int(row['correct'+t]), int(row['records']))
                require(row['acc'+t+'_pct'] == expected, f'{name} Acc@0.{t[0]} mismatch for {key}')
        require(not missing, f'Missing {len(missing)} rows from {name}')

    missing = set(product(registry, MODES, DATASETS,
                          [('size_occlusion' if group in ('obj_size','occlusion') else group, code)
                           for group, codes in GROUPS.items() for code in codes]))
    fine = {}
    for row in read('fine_grained.csv'):
        slug, mode, ds, group, code = (row[k] for k in ('slug','modality','dataset','category','code'))
        key = slug, mode, ds, (group, code)
        require(key in missing, f'Duplicate or unknown fine-grained row {key}')
        missing.remove(key)
        n, k = int(row['records']), int(row['correct50'])
        require(row['method'] == models[slug]['name'] and 0 <= k <= n <= counts[ds,'test'], f'Invalid subset {key}')
        require(counts.setdefault((ds,group,code), n) == n, f'Subset size mismatch for {key}')
        require(row['acc50_pct'] == pct(k,n), f'Subset Acc@0.5 mismatch for {key}')
        fine[slug,mode,ds,code] = n,k
    require(not missing, f'Missing {len(missing)} fine-grained rows')
    return rows, fine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=ROOT/'artifacts')
    parser.add_argument('--annotations', type=Path, help='Directory containing the rgbtvg_flir, rgbtvg_m3fd and rgbtvg_mfad annotation folders')
    parser.add_argument('--model')
    parser.add_argument('--modality', choices=MODES)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--split', choices=SPLITS)
    parser.add_argument('--input', type=Path, help='Score your own JSONL with official annotations')
    parser.add_argument('--precision', choices=[32,64], type=int, default=32)
    args = parser.parse_args()
    if args.annotations:
        args.annotations = annotation_root(args.annotations)
    if args.input:
        if not (args.annotations and args.dataset and args.split):
            parser.error('--input requires --annotations, --dataset and --split')
        records = annotations(args.annotations/args.dataset/f'{args.dataset}_{args.split}.pth')
        scores = score(args.input, len(records), records, args.precision)
        print('Subset\tSamples\tAcc@0.5 (%)\tAcc@0.7 (%)')
        for label, ids in [('all', slice(None))] + (list(subsets(args.annotations, args.dataset).items())
                                                   if args.split == 'test' else []):
            vals = scores[ids]
            name = '/'.join(label) if isinstance(label, tuple) else label
            print(name, len(vals), *(pct(int(sum(vals >= t)),len(vals)) or 'N/A' for t in (.5,.7)), sep='\t')
        return
    rows, fine = load_tables()
    count = total = groups = 0
    for r in rows:
        if any(v and v != r[k] for k,v in [('slug',args.model), ('modality',args.modality),
                                           ('dataset',args.dataset), ('split',args.split)]):
            continue
        ds, split, n = r['dataset'], r['split'], int(r['records'])
        require(ds in DATASETS and split in SPLITS and r['modality'] in MODES, 'Unknown split')
        ann = annotations(args.annotations/ds/f'{ds}_{split}.pth') if args.annotations else None
        scores = score(args.artifacts/r['path'], n, ann, int(r['precision']), r['sha256'])
        k50, k70 = [int(np.count_nonzero(scores >= t)) for t in (.5, .7)]
        require((k50,k70) == (int(r['correct50']),int(r['correct70'])), r['path'])
        if args.model:
            print(r['slug'], r['modality'], ds, split, n, pct(k50,n), pct(k70,n))
        if ann is not None and split == 'test':
            for (_, code), ids in subsets(args.annotations, ds).items():
                key = r['slug'], r['modality'], ds, code
                require((len(ids), int(sum(scores[ids]>=.5))) == fine[key], str(key))
                groups += 1
        count += 1
        total += n
    require(count, 'No matching streams')
    print(f'Passed {count} streams, {total} records, {groups} subset checks')


if __name__ == '__main__':
    main()
