"""Pinned DeepEyes assets, cached full verification under a process lock."""
import fcntl
import hashlib
import json
from pathlib import Path

REPO = 'ChenShawn/DeepEyes-7B'
REVISION = '3b31e4b342592d14cb12bb8434a6ea55e9cd78c8'
WEIGHTS = {'model-00001-of-00004.safetensors': '8034e6cba77cc04c72e63358d3937d19b9718121e12db79361b7d0919c95735d', 'model-00002-of-00004.safetensors': '2ccba9fbc2fae1cdaa2df297c2e2a1dff9e0cdb3e260e08501b2d93f4a2c9e9c', 'model-00003-of-00004.safetensors': '59747158d959097a73ab63d4856199d8c36f6263bc203a36c2e92fe889398860', 'model-00004-of-00004.safetensors': '12710351ff89c79cada405469ca839503b625b9ae25c609c7013eb35604a4a5b'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify(checkpoint, root):
    checkpoint = Path(checkpoint)
    source = Path(root) / 'configs/references/deepeyes/official_repository_files.json'
    spec = json.loads(source.read_text())
    if spec['repo'] != REPO or spec['revision'] != REVISION:
        raise ValueError('Unexpected DeepEyes repository or revision')
    files = [f for f in spec['files'] if f['rfilename'] != '.gitattributes']
    if {f['rfilename']: f['lfs']['sha256'] for f in files if f['rfilename'] in WEIGHTS} != WEIGHTS:
        raise ValueError('Official DeepEyes weight hashes differ from pinned values')
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for entry in files:
        p = checkpoint / entry['rfilename']
        stat = p.stat()
        if stat.st_size != entry['size']:
            raise ValueError(f'DeepEyes asset size mismatch: {p.name}')
        stats[p.name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]
    cache = checkpoint / 'integrity_verified.json'
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get('official_spec_sha256') == sha256(source) and old.get('file_stats') == stats:
            return {k: v for k, v in old.items() if k != 'file_stats'}
    hashes = {}
    for entry in files:
        p = checkpoint / entry['rfilename']
        hashes[p.name] = sha256(p)
        if entry.get('lfs'):
            if hashes[p.name] != entry['lfs']['sha256']:
                raise ValueError(f'Official DeepEyes SHA256 mismatch: {p.name}')
        else:
            data = p.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official DeepEyes Git blob mismatch: {p.name}')
    result = dict(repo=REPO, revision=REVISION, sha256=hashes, official_spec_sha256=sha256(source))
    tmp = cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    tmp.replace(cache)
    return result
