"""Pinned Youtu-VL assets, cached full verification under a process lock."""
import fcntl
import hashlib
import json
from pathlib import Path

REPO = 'tencent/Youtu-VL-4B-Instruct'
REVISION = '8d30a0e49662a1d628a472b12df264dbcd768753'
WEIGHTS = {'model-00001-of-00003.safetensors': '107939f0c4aaf5fdc7c5d9f4ad741546e4ebaef32fcd93d36a462f1e5ea04d0b', 'model-00002-of-00003.safetensors': 'f7898bdeb9c5cbc996c0a2789c7b3495c3faa179c9690cb2c01bad65b615250e', 'model-00003-of-00003.safetensors': '548ebf9f8deea536596d6dffc3fed769a60f15e414e6fb9f735a7bb7fa627340'}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify(checkpoint, root):
    checkpoint = Path(checkpoint)
    source = Path(root) / 'configs/references/youtuvl/official_repository_files.json'
    spec = json.loads(source.read_text())
    if spec['repo'] != REPO or spec['revision'] != REVISION:
        raise ValueError('Unexpected Youtu-VL repository or revision')
    files = [f for f in spec['files'] if f['rfilename'] != '.gitattributes']
    if {f['rfilename']: f['lfs']['sha256'] for f in files if f['rfilename'] in WEIGHTS} != WEIGHTS:
        raise ValueError('Official Youtu-VL weight hashes differ from pinned values')
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for entry in files:
        p = checkpoint / entry['rfilename']
        stat = p.stat()
        if stat.st_size != entry['size']:
            raise ValueError(f'Youtu-VL asset size mismatch: {p.name}')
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
                raise ValueError(f'Official Youtu-VL SHA256 mismatch: {p.name}')
        else:
            data = p.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official Youtu-VL Git blob mismatch: {p.name}')
    result = dict(repo=REPO, revision=REVISION, sha256=hashes, official_spec_sha256=sha256(source))
    tmp = cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    tmp.replace(cache)
    return result
