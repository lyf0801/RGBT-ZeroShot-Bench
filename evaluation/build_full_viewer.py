"""Build an offline test-set viewer from local dataset images and released results."""
import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

from metrics import DATASETS, MODES, GROUPS, annotation_root, annotations, score, require

ROOT = Path(__file__).resolve().parents[1]
START = '<script id="snapshot" type="application/json">'
CHUNK_SIZE = 50


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')


def read_records(vg, ds):
    return annotations(annotation_root(vg) / ds / f'{ds}_test.pth')


def scene_metadata(ds, records, indices):
    rows = [records[i] for i in indices]
    name, info = rows[0][:2]
    require(Path(name).name == name and name not in ('.', '..'), 'Invalid image name')
    require(1 <= len(rows) <= 5, f'Unexpected query count for {name}')
    return dict(dataset='Ref' + ds[7:].upper(), image_id=Path(name).stem, test_indices=indices,
                gt=[[x,y,x+w,y+h] for x,y,w,h in (r[2] for r in rows)],
                size=[info['width'],info['height']], expressions=[r[3].strip() for r in rows],
                lighting=[int(r[4]) for r in rows], sizes=[r[5] for r in rows],
                occlusion=[int(r[9]) for r in rows],
                weather=[GROUPS['weather'][r[8]] for r in rows],
                category=[GROUPS['scene'][r[7]] for r in rows])


def predictions(repo, artifacts, ds, records, slugs):
    with (repo / 'results/predictions.csv').open(encoding='utf-8') as f:
        files = {(r['slug'],r['modality']):r for r in csv.DictReader(f)
                 if r['dataset'] == ds and r['split'] == 'test'}
    require(len(files) == len(slugs)*len(MODES), f'Incomplete manifest for {ds}')
    bank = []
    for slug in slugs:
        modes = []
        for mod in MODES:
            item = files[slug,mod]
            path = artifacts / item['path']
            require(path.resolve().is_relative_to(artifacts.resolve()), 'Invalid prediction path')
            values = score(path, int(item['records']), records, int(item['precision']), item['sha256'])
            for threshold, field in ((.5,'correct50'),(.7,'correct70')):
                require(int((values >= threshold).sum()) == int(item[field]), f'Count mismatch in {path}')
            data = [None] * len(records)
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    data[row['index']] = [row['pred_xyxy'],row['iou']]
            modes.append(data)
        bank.append(modes)
    return bank


def subset(bank, indices):
    return [[[mode[i] for i in indices] for mode in methods] for methods in bank]


def build(repo, vg, artifacts, output):
    html = (repo / 'docs/index.html').read_text(encoding='utf-8')
    before, payload = html.split(START, 1)
    snapshot, after = payload.split('</script>', 1)
    meta = json.loads(snapshot)
    # Keep the preview scenes first so direct comparison links open the same scene.
    rank = {(s['dataset'],s['test_indices'][0]):i for i,s in enumerate(meta['scenes'])}
    slugs = [m[0] for m in meta['models']]
    all_scenes = []
    for ds in DATASETS:
        records = read_records(vg, ds)
        names = {}
        for i, row in enumerate(records):
            names.setdefault(row[0], []).append(i)
        for name, ids in names.items():
            data = scene_metadata(ds, records, ids)
            pair = [vg / 'image_data' / ds[7:] / ch / name for ch in ('rgb','ir')]
            for image in pair:
                if not image.is_file():
                    raise FileNotFoundError(image)
            sources = [quote(Path(os.path.relpath(p,output)).as_posix()) for p in pair]
            all_scenes.append((ds,data,sources))
    all_scenes.sort(key=lambda a:rank.get((a[1]['dataset'],a[1]['test_indices'][0]),len(rank)))
    require([s for _,s,_ in all_scenes[:len(rank)]] == meta['scenes'], 'Preview and test annotations differ')
    chunks = output / 'predictions'
    output.mkdir(exist_ok=False,parents=True)
    chunks.mkdir()
    # The HTML contains the browsing index. Boxes are loaded in small groups on demand.
    metadata = [s for _,s,_ in all_scenes]
    for ds in DATASETS:
        bank = predictions(repo, artifacts, ds, read_records(vg, ds), slugs)
        indices = [i for i, (d,_,_) in enumerate(all_scenes) if ds == d]
        for j in range(0,len(indices),CHUNK_SIZE):
            name = f'{ds}_{j//CHUNK_SIZE}.js'
            batch = {}
            for i in indices[j:j+CHUNK_SIZE]:
                item = metadata[i]
                item['chunk'] = name
                batch[i] = subset(bank, item['test_indices'])
                if i < len(rank):
                    require(batch[i] == meta['examples'][i], f'Preview disagreement at scene {i}')
            (chunks / name).write_text('window.loadPredictions(' + encode(batch) + ');\n', encoding='utf-8')
        del bank
        print(f'{ds} · {len(indices)} pairs verified', flush=True)
    meta.update(scenes=metadata,images=[v for _,_,pair in all_scenes for v in pair],examples=meta['examples'][:9])
    (output / 'index.html').write_text(before + START + encode(meta) + '</script>' + after, encoding='utf-8')
    print(output / 'index.html')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', '--vg', required=True, type=Path, help='Dataset root containing both images and annotations (see docs/inference.md)')
    p.add_argument('--artifacts', type=Path, default=ROOT / 'artifacts')
    p.add_argument('--output', type=Path, default=ROOT / 'runs' / 'full-test-viewer', help='A new directory')
    args = p.parse_args()
    build(ROOT, args.dataset_root.resolve(), args.artifacts.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
