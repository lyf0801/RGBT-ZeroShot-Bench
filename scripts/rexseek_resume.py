"""Durable JSONL checkpoints shared by both RexSeek cascade stages."""
import json
import os
from pathlib import Path


def read_rows(path, repair_tail=False):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open('r+b' if repair_tail else 'rb') as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('Expected a JSON object')
            except (ValueError, UnicodeDecodeError):
                # Only a torn final write is recoverable; never hide corrupt
                # complete records or corruption in the middle of a file.
                if repair_tail and not line.endswith(b'\n') and not f.read(1):
                    f.seek(offset)
                    f.truncate()
                    f.flush()
                    os.fsync(f.fileno())
                    break
                raise ValueError(f'Corrupt JSONL record: {path} at byte {offset}')
            rows.append(row)
            if repair_tail and not line.endswith(b'\n'):
                f.seek(0, 2)
                f.write(b'\n')
                f.flush()
                os.fsync(f.fileno())
    return rows


def append_row(f, row):
    f.write(json.dumps(row, ensure_ascii=False) + '\n')
    f.flush()
    os.fsync(f.fileno())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        f.write(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def validate_prefix(rows, expected, fields, path):
    if len(rows) > len(expected):
        raise ValueError(f'Too many saved records: {path}')
    for i, (row, identity) in enumerate(zip(rows, expected)):
        if any(row.get(k) != identity[k] for k in fields):
            raise ValueError(f'Saved sample identity mismatch: {path}, record {i}')
