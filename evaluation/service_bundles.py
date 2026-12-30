"""Materialize the upstream GroundingPI and GroundAnything service layouts."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile


SERVICES = {
    'groundingpi': ('GroundingPI', 'transformers', 'vlm'),
    'groundanything': ('GroundAnything', 'sglang', 'dlm_bundle_custom'),
}


def extract_dependency(model, repo):
    """Let the pinned upstream tool verify and extract the bundled code."""
    dependency = SERVICES[model][1]
    subprocess.run([sys.executable, '-B', 'scripts/prepare_dependencies.py',
                    '--name', dependency, '--apply'], cwd=repo, check=True)


def check_service_packages(python):
    """Check the one cuDNN metadata override in the recorded service prefix."""
    result = subprocess.run([python, '-m', 'pip', 'check'], capture_output=True, text=True)
    print(result.stdout, end='')
    if not result.returncode and not result.stderr:
        return
    line = result.stdout.strip()
    if (result.stderr or result.returncode != 1 or '\n' in line or
            not line.startswith('torch 2.9.1 has requirement nvidia-cudnn-cu12==9.10.2.21;') or
            not line.endswith('but you have nvidia-cudnn-cu12 9.16.0.29.')):
        raise SystemExit(result.stderr or 'Unexpected service dependency conflict')
    print('Checking the recorded cuDNN override used with PyTorch 2.9.1.')
    subprocess.run([python, '-c',
                    'import torch,importlib.metadata as md,sys\n'
                    'if (md.version("torch") != "2.9.1" or '
                    'md.version("nvidia-cudnn-cu12") != "9.16.0.29" or '
                    '(torch.backends.cudnn.version() or 0) < 91500):\n'
                    '    sys.exit("Unexpected torch or cuDNN runtime")'], check=True)


def build(model, record, weights, sources, env, digest):
    if model not in SERVICES:
        raise SystemExit('Only groundingpi and groundanything require this command.')
    name, _, folder = SERVICES[model]
    repo = (sources / name).resolve(strict=True)
    checkpoint = (weights / model).resolve(strict=True)
    destination = repo / 'weights' / folder
    if not destination.resolve().is_relative_to(repo):
        raise SystemExit(f'Unsafe service destination {destination}')
    receipt = json.loads((checkpoint / 'integrity_verified.json').read_text())
    if receipt.get('revision') != record['revision']:
        raise SystemExit('Unexpected revision. Check the downloaded snapshot.')
    for filename, expected in record['manifest'].items():
        if digest(checkpoint / filename) != expected:
            raise SystemExit(f'Unexpected SHA-256 for {filename}')
    extract_dependency(model, repo)
    if os.path.lexists(destination):
        print('Leaving existing service directory untouched', destination)
        return
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / 'bundle'
        if model == 'groundingpi':
            # The server requires a real subdirectory under its source root.
            staging.mkdir()
            for src in checkpoint.iterdir():
                if src.is_file():
                    if src.suffix == '.safetensors':
                        (staging / src.name).symlink_to(src)
                    else:
                        shutil.copyfile(src, staging / src.name)
        else:
            base = Path(tmp) / 'base'
            base.mkdir()
            for src in checkpoint.iterdir():
                if src.is_file() and src.name not in ('model.safetensors', 'chat_template.jinja'):
                    (base / src.name).symlink_to(src)
            template = json.loads((checkpoint / 'tokenizer_config.json').read_text())['chat_template']
            (base / 'chat_template.jinja').write_text(template, encoding='utf-8')
            subprocess.run([str(env / 'bin/python'), '-B', '-m', 'infer.dlm.build_public_model_bundle',
                            '--kind', 'dlm', '--label', 'groundinganything', '--base', str(base),
                            '--source', str(checkpoint), '--destination', str(staging)],
                           cwd=repo, check=True)
        staging.rename(destination)

