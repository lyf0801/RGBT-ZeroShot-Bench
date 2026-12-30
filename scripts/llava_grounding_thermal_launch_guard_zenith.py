"""Guard the Thermal output before loading LLaVA-Grounding on a shared mount."""
import argparse
import contextlib
import datetime
import json
import os
from pathlib import Path
import socket
import sys
import time
import uuid


def prediction_snapshot(output):
    result = {}
    for path in output.glob('*/*predictions*'):
        if path.is_file():
            stat = path.stat()
            result[str(path.relative_to(output))] = (stat.st_size, stat.st_mtime_ns)
    return result


def require_idle(output, seconds):
    before = prediction_snapshot(output)
    if before and seconds:
        print(f'[LLaVA-Grounding T] Checking for an existing writer ({seconds:g}s)...', flush=True)
        time.sleep(seconds)
    after = prediction_snapshot(output)
    if before != after:
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        raise RuntimeError('Thermal predictions are still being written by another task; '
                           'do not launch a second writer: ' + ', '.join(changed))


def validate_cached_order(output):
    """Fail before GPU loading; evaluator still performs annotation/IoU checks."""
    checked = 0
    for path in sorted(output.glob('*/*_predictions.jsonl')):
        with path.open('rb') as stream:
            for index, line in enumerate(stream):
                try:
                    row = json.loads(line)
                except ValueError:
                    # Leave only torn final writes to the evaluator's existing
                    # durable resume code; never silently drop complete rows.
                    if not line.endswith(b'\n') and not stream.read(1):
                        break
                    raise ValueError(f'Corrupt cached row: {path}:{index + 1}')
                if not isinstance(row, dict) or row.get('index') != index:
                    saved = row.get('index') if isinstance(row, dict) else None
                    raise ValueError(f'Cached index mismatch: {path}:{index + 1}; '
                                     f'expected={index}, saved={saved}; audit duplicates before resuming')
                checked += 1
    print(f'[LLaVA-Grounding T] Cached index order passed: {checked:,} rows', flush=True)
    return checked


@contextlib.contextmanager
def shared_output_guard(output):
    """Atomic shared-directory ownership, with no unsafe stale-lock stealing."""
    output = Path(output).resolve()
    lock = output.with_name(output.name + '.writer.lock.d')
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.mkdir()
    except FileExistsError:
        try:
            owner = (lock/'owner.json').read_text().strip()
        except OSError:
            owner = 'owner metadata not yet available'
        raise RuntimeError(f'Output already reserved: {lock}; owner={owner}. '
                           'Do not remove this directory until that task is confirmed stopped.')
    token = uuid.uuid4().hex
    owner = dict(token=token, host=socket.gethostname(), pid=os.getpid(),
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), output=str(output))
    owner_path = lock/'owner.json'
    try:
        with owner_path.open('x') as stream:
            json.dump(owner, stream, ensure_ascii=False); stream.write('\n')
            stream.flush(); os.fsync(stream.fileno())
        yield
    finally:
        # Remove only this launcher's own lock, never another task's ownership.
        if owner_path.exists() and json.loads(owner_path.read_text()).get('token') == token:
            owner_path.unlink()
            lock.rmdir()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--observe-seconds', type=float, default=12.)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if not 0 <= args.observe_seconds <= 60:
        p.error('--observe-seconds must be between 0 and 60')
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command:
        p.error('missing evaluator command')
    with shared_output_guard(args.output):
        require_idle(args.output, args.observe_seconds)
        validate_cached_order(args.output)
        # Keep directory ownership through evaluation AND final verification.
        import subprocess
        status = subprocess.call(command)
    return status


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as error:
        print(f'[LLaVA-Grounding T] {error}', file=sys.stderr, flush=True)
        sys.exit(2)
