#!/usr/bin/env bash
BENCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_WORKSPACE="$(cd -- "$BENCH_ROOT/../.." && pwd -P)"
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_MODEL="${SHIKRA_LLAMA1_BASE:-$ROOT/checkpoints/llama-7b-hf}"
DELTA_MODEL="$ROOT/checkpoints/shikra-7b-delta-v1"
MERGED_MODEL="$ROOT/checkpoints/shikra-7b"
PYTHON="${PYTHON:-$ROOT/.venvs/shikra/bin/python}"
HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface_shikra}"
TMPDIR="${TMPDIR:-${HOME}/.tmp/shikra}"
BASE_REPO="huggyllama/llama-7b"
BASE_REVISION="4782ad278652c7c71b72204d462d6d01eaaf7549"
export HF_HOME TMPDIR PIP_CACHE_DIR="${PIP_CACHE_DIR:-${HOME}/.cache/pip_shikra}"
mkdir -p "$HF_HOME" "$TMPDIR" "$PIP_CACHE_DIR"

if [[ ! -x "$PYTHON" ]]; then
  "${BENCH_WORKSPACE}/miniconda3/envs/pytorch2.3.1/bin/python" -m venv --system-site-packages "$ROOT/.venvs/shikra"
  PYTHON="$ROOT/.venvs/shikra/bin/python"
  "$PYTHON" -m pip install --index-url https://pypi.org/simple --no-deps \
    "transformers @ git+https://github.com/huggingface/transformers@cae78c46" \
    accelerate==0.28.0 sentencepiece==0.2.0 nltk==3.8.1
fi

if ! "$PYTHON" -c 'import tokenizers, huggingface_hub, mmengine; assert tokenizers.__version__ == "0.13.3"; assert huggingface_hub.__version__ == "0.25.2"' 2>/dev/null; then
  "$PYTHON" -m pip install --index-url https://pypi.org/simple --no-deps \
    tokenizers==0.13.3 huggingface_hub==0.25.2 mmengine==0.10.7 \
    rich==13.9.4 termcolor==3.3.0 markdown-it-py==3.0.0 mdurl==0.1.2
fi

"$PYTHON" - "$ROOT" "$HF_HOME" <<'PY'
import json, os, sys
from pathlib import Path
source = Path(sys.argv[1])/'checkpoints/clip-vit-large-patch14'
meta = json.loads((source/'integrity_verified.json').read_text())
cache = Path(sys.argv[2])/'hub/models--openai--clip-vit-large-patch14'
snapshot = cache/'snapshots'/meta['revision']
snapshot.mkdir(parents=True, exist_ok=True)
(cache/'refs').mkdir(exist_ok=True)
(cache/'refs/main').write_text(meta['revision'])
for name in meta['selected_files']:
    target = snapshot/name
    if not target.exists():
        target.symlink_to((source/name).resolve())
PY

"$PYTHON" - <<'PY'
import torch, transformers
assert torch.__version__.startswith('2.3.1'), torch.__version__
assert transformers.__version__.startswith('4.28.0.dev0'), transformers.__version__
print('Shikra runtime:', 'torch', torch.__version__, 'transformers', transformers.__version__)
PY

"$PYTHON" - "$ROOT" "$DELTA_MODEL" "$BASE_MODEL" "$BASE_REPO" "$BASE_REVISION" <<'PY'
import json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
root, out, base = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
repo, revision = 'shikras/shikra-7b-delta-v1', '3f9519647a3ce92099a201741a9a63e0e9b9b4cf'
snapshot_download(repo_id=repo, revision=revision, local_dir=str(out),
    cache_dir=str(Path(os.environ['HF_HOME'])/'hub'),
    allow_patterns=['*.bin', '*.json', '*.model', '*.txt', '*.md'], max_workers=2)
meta = json.loads((root/'runs/shikra_setup/shikra-7b-delta-v1.json').read_text())
expected = {x['rfilename']: x['lfs'] for x in meta['siblings'] if x.get('lfs') and x['rfilename'].endswith('.bin')}
verified = {}
import hashlib
for name, info in expected.items():
    path = out/name
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    actual = h.hexdigest()
    if path.stat().st_size != info['size'] or actual != info['sha256']:
        raise RuntimeError(f'Official Shikra delta integrity failure: {name}')
    verified[name] = actual
    print('SHA256 verified', name, flush=True)
manifest = dict(repo=repo, revision=revision, sha256=verified)
tmp = out/'integrity_verified.json.tmp'
tmp.write_text(json.dumps(manifest, indent=2)+'\n')
tmp.replace(out/'integrity_verified.json')

base_repo, base_revision = sys.argv[4], sys.argv[5]
base.mkdir(parents=True, exist_ok=True)
has_weights = any(base.glob('*.safetensors')) or any(base.glob('pytorch_model*.bin'))
if not has_weights:
    from huggingface_hub import HfApi
    try:
        HfApi().whoami(token=True)
    except Exception as exc:
        raise SystemExit(
            'No LLaMA-1 base weights found and no Hugging Face login is available. '
            'Obtain Meta LLaMA-1 access, then either place its HF-format 7B files in '
            f'{base}, or authenticate with: {sys.executable} -c "from huggingface_hub import login; login()". '
            'and rerun this script.'
        ) from exc
    info = HfApi().model_info(base_repo, revision=base_revision, token=True, files_metadata=True)
    snapshot_download(repo_id=base_repo, revision=base_revision, local_dir=str(base),
        cache_dir=str(Path(os.environ['HF_HOME'])/'hub'), token=True,
        allow_patterns=['*.safetensors', '*.json', 'tokenizer.model'], max_workers=2)
    base_hashes = {}
    for item in info.siblings:
        if not item.rfilename.endswith('.safetensors'):
            continue
        path = base/item.rfilename
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8*1024**2), b''):
                h.update(block)
        actual = h.hexdigest()
        if item.lfs and (path.stat().st_size != item.lfs.size or actual != item.lfs.sha256):
            raise RuntimeError(f'Official LLaMA-1 base integrity failure: {item.rfilename}')
        base_hashes[item.rfilename] = actual
    base_manifest = dict(repo=base_repo, revision=base_revision, sha256=base_hashes)
    base_tmp = base/'integrity_verified.json.tmp'
    base_tmp.write_text(json.dumps(base_manifest, indent=2)+'\n')
    base_tmp.replace(base/'integrity_verified.json')
    print('Official LLaMA-1 7B base downloaded and verified')
else:
    if not (base/'integrity_verified.json').exists():
        local_hashes = {}
        for path in sorted([*base.glob('*.safetensors'), *base.glob('pytorch_model*.bin')]):
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(8*1024**2), b''):
                    h.update(block)
            local_hashes[path.name] = h.hexdigest()
        manifest = dict(source='user-supplied-local-LLaMA-1-base', sha256=local_hashes)
        tmp = base/'integrity_verified.json.tmp'
        tmp.write_text(json.dumps(manifest, indent=2)+'\n')
        tmp.replace(base/'integrity_verified.json')
    print('Using locally supplied LLaMA-1 base weights:', base)
PY

"$PYTHON" - "$BASE_MODEL/config.json" <<'PY'
import json, os, sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text())
expected=dict(model_type='llama', hidden_size=4096, intermediate_size=11008,
              num_hidden_layers=32, num_attention_heads=32,
              max_position_embeddings=2048, vocab_size=32000)
bad={k:(c.get(k),v) for k,v in expected.items() if c.get(k)!=v}
if bad:
    raise SystemExit(f'Base is not the expected LLaMA-1 7B architecture: {bad}')
print('Verified LLaMA-1 7B base config')
PY

if [[ ! -f "$MERGED_MODEL/config.json" ]]; then
  mkdir -p "$MERGED_MODEL"
  cd "$ROOT/vendor/Shikra/mllm/models/shikra"
  PYTHONPATH="$ROOT/vendor/Shikra${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" apply_delta.py \
    --base "$BASE_MODEL" --target "$MERGED_MODEL" --delta "$DELTA_MODEL"
fi

"$PYTHON" - "$MERGED_MODEL" "$BASE_MODEL" <<'PY'
import hashlib, json, sys
from pathlib import Path
merged, base = map(Path, sys.argv[1:])
files = sorted([*merged.glob('*.safetensors'), *merged.glob('pytorch_model*.bin')])
if not files:
    raise SystemExit(f'No merged Shikra weights found under {merged}')
hashes = {}
for path in files:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    hashes[path.name] = h.hexdigest()
manifest = dict(model='Shikra-7B', source_repo='shikras/shikra',
    source_commit='ff79a4ced85d21739e1a4c5cec9e1e8f896b962c',
    delta=json.loads((merged.parent/'shikra-7b-delta-v1/integrity_verified.json').read_text()),
    base=json.loads((base/'integrity_verified.json').read_text()), sha256=hashes)
tmp=merged/'integrity_verified.json.tmp';tmp.write_text(json.dumps(manifest,indent=2)+'\n');tmp.replace(merged/'integrity_verified.json')
PY

echo "Shikra weights are merged at $MERGED_MODEL"
