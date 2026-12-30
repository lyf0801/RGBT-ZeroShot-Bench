"""Pinned official complete OV2 assets; every runtime file is verified."""
import fcntl
import hashlib
import json
from pathlib import Path

SPECS = {'onevision2': dict(repo='lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct', revision='878cde7e04fd962a6082951d8f83083a73fea588', directory='llava-onevision-2-8b-instruct')}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(key, checkpoint, root):
    checkpoint = Path(checkpoint)
    source = Path(root) / f'configs/references/{key}/official_repository_files.json'
    official = json.loads(source.read_text())
    spec = SPECS[key]
    if any(official[k] != spec[k] for k in ('repo', 'revision')):
        raise ValueError('Official repository/revision changed')
    suffixes = ('.safetensors', '.json', '.py', '.txt', '.model', '.bin', '.pth', '.jinja')
    files = [f for f in official['files'] if '/' not in f['rfilename']
             and f['rfilename'].endswith(suffixes) and f['rfilename'] != 'training_args.bin']
    if len([f for f in files if f['rfilename'].endswith('.safetensors')]) != 4:
        raise ValueError('Expected the four complete, nonquantized official weight shards')
    lock = (checkpoint / '.verification.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    stats = {}
    for entry in files:
        p = checkpoint / entry['rfilename']
        st = p.stat()
        if st.st_size != entry['size']:
            raise ValueError(f'Official asset size mismatch: {p}')
        stats[p.name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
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
                raise ValueError(f'Official LFS SHA256 mismatch: {p.name}')
        else:
            data = p.read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != entry['blobId']:
                raise ValueError(f'Official Git blob mismatch: {p.name}')
    result = dict(repo=spec['repo'], revision=spec['revision'], sha256=hashes,
                  official_spec_sha256=sha256(source))
    temp = cache.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(result, file_stats=stats), indent=2) + '\n')
    temp.replace(cache)
    return result
