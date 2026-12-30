"""Fetch and verify LION's officially linked RAM checkpoint."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
# Official README's old Space name redirects to this canonical repository.
REPO = 'xinyu1205/recognize-anything'
REVISION = '7c76cec1377de0d46df8091a032c4b667aea4459'
FILENAME = 'ram_swin_large_14m.pth'
SHA256 = '15c729c793af28b9d107c69f85836a1356d76ea830d4714699fb62e55fcc08ed'

if __name__ == '__main__':
    subprocess.run([sys.executable, str(ROOT/'scripts/download_verified_hf.py'),
        REPO, str(ROOT/'checkpoints'), '--repo-type', 'space', '--revision', REVISION,
        '--workers', '24', '--direct-cdn', '--no-manifest', '--files', FILENAME], check=True)
    # This is the standard huggingface_hub local-dir metadata format. It lets
    # the original downloader reuse this verified file without transferring it again.
    metadata = ROOT/'checkpoints/.cache/huggingface/download'/f'{FILENAME}.metadata'
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(f'{REVISION}\n{SHA256}\n{time.time()}\n')
    provenance = ROOT/'checkpoints/lion-flant5-xxl/ram_provenance.json'
    provenance.write_text(json.dumps(dict(repo=REPO, revision=REVISION, sha256=SHA256), indent=2)+'\n')
