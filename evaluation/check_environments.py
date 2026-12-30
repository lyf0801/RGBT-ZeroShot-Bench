"""Check per-mode profiles and the reader-facing import matrix without a GPU."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    folder = root / 'configs/environments'
    entries = json.loads((root / 'configs/launchers.json').read_text())
    models = json.loads((root / 'configs/model_assets.json').read_text())['models']
    with (folder / 'versions.csv').open(newline='') as fh:
        rows = list(csv.DictReader(fh))
    matrix = {row['model']: row for row in rows}
    if len(matrix) != len(rows) or set(matrix) != set(entries):
        raise ValueError('Duplicate or missing model in versions.csv')
    used = set()
    for model, row in matrix.items():
        if row.get('method') != models[model]['name']:
            raise ValueError('Display name mismatch in versions.csv for ' + model)
        data = json.loads((folder / 'models' / (model + '.json')).read_text())
        cfg = data
        key = model
        if set(cfg['modes']) != set(entries[model]):
            raise ValueError('Missing launcher mode for ' + key)
        file = root / cfg['requirements']
        if file.parent != folder / 'requirements' or file.stem != row['requirements']:
            raise ValueError('Requirement path differs for ' + key)
        if hashlib.sha256(file.read_bytes()).hexdigest()[:12] != file.stem:
            raise ValueError('Dependency content changed for ' + key)
        used.add(file)
        if cfg['python_patch'] != row['python']:
            raise ValueError('Interpreter mismatch for ' + key)
        pins = dict(line.split('==', 1) for line in file.read_text().splitlines() if '==' in line)
        for name in ('torch', 'torchvision', 'transformers', 'tokenizers', 'huggingface-hub',
                     'numpy', 'pillow', 'accelerate'):
            rec = cfg['rgb_imports'].get(name, {})
            version = rec.get('version', '')
            if row[name] != version:
                raise ValueError('Import version mismatch for ' + key + ' ' + name)
            if not version:
                continue
            pin = cfg['source_builds'].get(name, pins.get(name, ''))
            if pin not in {version, version.split('+')[0]}:
                raise ValueError(f'{key} {name} imported {version}, found pin {pin!r}')
    if used != set((folder / 'requirements').glob('*.txt')):
        raise ValueError('Unreferenced requirements file')
    print(f'Checked {len(entries)} methods, {sum(map(len, entries.values()))} mode mappings and {len(used)} dependency files.')


if __name__ == '__main__':
    check()

