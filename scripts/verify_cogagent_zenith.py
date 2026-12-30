"""Check official files once; reuse a checksum receipt only while file stats match."""
import fcntl
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = 'zai-org/cogagent-chat-hf'
REVISION = '26eec27a44348fbe0c9fad89348cf6a505f5a5ae'
SOURCE_REVISION = 'f7283b2c8d26cd7f932d9a5f7f5f9307f568195d'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''): h.update(block)
    return h.hexdigest()


def verify(checkpoint):
    from rexseek_resume import atomic_json
    checkpoint = Path(checkpoint)
    source = ROOT/'configs/references/cogagent'
    if (source/'source_commit.txt').read_text().strip() != SOURCE_REVISION:
        raise ValueError('Official source revision mismatch')
    expected = json.loads((source/'official_repository_files.json').read_text())
    if expected['repo'] != REPO or expected['revision'] != REVISION:
        raise ValueError('Official file list revision mismatch')
    integrity = json.loads((checkpoint/'integrity_verified.json').read_text())
    if integrity.get('repo') != REPO or integrity.get('revision') != REVISION:
        raise ValueError('Checkpoint repo/revision mismatch')
    cache = ROOT / '.cache/cogagent-verification'
    cache.mkdir(parents=True, exist_ok=True)
    lock = (cache/'.verification.lock').open('a')
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Bind receipts to the actual mount's inode, size and modification time.
        stats = {}
        for entry in expected['files']:
            name = entry['rfilename']; path = checkpoint/name; stat = path.stat()
            if stat.st_size != entry['size']: raise ValueError(f'File size mismatch: {name}')
            stats[name] = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        receipt_path = cache/'.verified_file_stats.json'
        old = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        expected_manifest = sha256(source/'official_repository_files.json')
        cached = (old.get('stats') == stats and old.get('official_manifest_sha256') == expected_manifest
                  and old.get('integrity_sha256') == sha256(checkpoint/'integrity_verified.json'))
        for entry in expected['files']:
            name = entry['rfilename']; path = checkpoint/name
            if entry.get('lfs'):
                digest = entry['lfs']['sha256']
                if integrity['sha256'].get(name) != digest: raise ValueError(f'Official SHA manifest mismatch: {name}')
                if not cached and sha256(path) != digest: raise ValueError(f'Official weight checksum failure: {name}')
            else:
                data = path.read_bytes()
                actual = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
                if actual != entry['blobId']: raise ValueError(f'Official source/config blob mismatch: {name}')
        if not cached:
            atomic_json(receipt_path, dict(stats=stats, official_manifest_sha256=expected_manifest,
                                          integrity_sha256=sha256(checkpoint/'integrity_verified.json')))
        print(f'Official CogAgent integrity verified ({"unchanged checksum receipt" if cached else "full SHA256"})', flush=True)
    tokenizer = ROOT/'checkpoints/vicuna-7b-v1.5-tokenizer'
    if sha256(tokenizer/'tokenizer.model') != '9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347':
        raise ValueError('Official Vicuna tokenizer checksum mismatch')
    return dict(repo=REPO, revision=REVISION, official_manifest_sha256=expected_manifest,
                model_files={e['rfilename']:e.get('lfs',{}).get('sha256',e.get('blobId')) for e in expected['files']},
                tokenizer_files={p.name:sha256(p) for p in sorted(tokenizer.iterdir()) if p.suffix in ('.model','.json')})
