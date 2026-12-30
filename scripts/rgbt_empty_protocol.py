"""Strict resume guard: a changed protocol can reset only an entirely empty run."""
import json
from pathlib import Path


def prediction_files(output):
    return [p for p in Path(output).rglob('*_predictions.jsonl*') if p.is_file()]


def ensure_compatible(path, expected, *, resume, reset_empty):
    path = Path(path)
    rows_exist = any(p.stat().st_size for p in prediction_files(path.parent))
    if path.exists():
        if not resume:
            raise FileExistsError(f'Output exists: {path.parent}; use --resume')
        old = json.loads(path.read_text())
        changed = [k for k, v in expected.items() if old.get(k) != v]
        if changed:
            if rows_exist or not reset_empty:
                raise ValueError(f'Protocol mismatch: {changed}; reset is permitted only with '
                                 '--reset-empty-protocol and NO saved prediction data')
            print(f'Resetting empty protocol: {path}; changed={changed}', flush=True)
    elif rows_exist:
        raise ValueError(f'Prediction data exists without protocol: {path.parent}')
