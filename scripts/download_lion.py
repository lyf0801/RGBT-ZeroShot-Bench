"""Download official LION components into the home filesystem, resumably."""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi
from lion_runtime import WEIGHT_REVISION, T5_REVISION

ROOT = Path(__file__).resolve().parents[1]


def download(repo, revision, directory, patterns):
    api = HfApi()
    info = api.model_info(repo, revision=revision, files_metadata=True)
    import fnmatch
    selected = [entry.rfilename for entry in info.siblings
                if any(fnmatch.fnmatch(entry.rfilename, pattern) for pattern in patterns)]
    def fetch(names):
        subprocess.run([sys.executable, str(ROOT / 'scripts/download_verified_hf.py'),
                        repo, str(directory), '--revision', info.sha,
                        '--workers', '24', '--direct-cdn', '--no-manifest',
                        '--files', *names], check=True)
    small = [s.rfilename for s in info.siblings if s.rfilename in selected and not s.lfs]
    large = [s.rfilename for s in info.siblings if s.rfilename in selected and s.lfs]
    if small:
        fetch(small)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda name: fetch([name]), large))
    hashes = {}
    for entry in info.siblings:
        path = directory / entry.rfilename
        if path.is_file() and entry.lfs:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b''):
                    digest.update(block)
            actual = digest.hexdigest()
            if actual != entry.lfs.sha256:
                raise ValueError(f'Checksum mismatch: {path}')
            hashes[entry.rfilename] = actual
    (directory / 'integrity_verified.json').write_text(json.dumps(
        dict(repo=repo, revision=info.sha, sha256=hashes), indent=2) + '\n')
    print(f'Verified {repo}: {len(hashes)} large files', flush=True)


if __name__ == '__main__':
    download('daybreaksly/LION-FlanT5-XXL', WEIGHT_REVISION,
             ROOT / 'checkpoints/lion-flant5-xxl', ['*.pth', '*.json', '*.md'])
    download('google/flan-t5-xxl', T5_REVISION,
             ROOT / 'checkpoints/flan-t5-xxl', ['*.safetensors', '*.json', 'spiece.model'])
    subprocess.run([sys.executable, str(ROOT/'scripts/download_lion_ram.py')], check=True)
