#!/usr/bin/env python3
"""Install only InternVL2's pinned FlashAttention wheel; leave shared environments alone."""
import argparse
import fcntl
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import sysconfig
import tempfile
from datetime import datetime, timezone
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WHEEL = 'flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
WHEEL_SHA256 = 'f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb'
WHEEL_URL = 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/' + WHEEL.replace('+', '%2B')


def prepare_output(output):
    """Keep old eager results intact, and never rename an active evaluator's directory."""
    protocol = output / 'protocol.json'
    if not protocol.is_file():
        return
    previous = json.loads(protocol.read_text())
    if previous.get('attention') != 'official eager fallback; flash_attn unavailable':
        return
    with (output / '.evaluation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                'The old InternVL2 eager evaluator is still running. Stop that process before '
                'restarting the same bash command; its predictions cannot be mixed with FlashAttention2.'
            ) from exc
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archived = output.with_name(output.name + '_eager_' + stamp)
        output.rename(archived)
        print(f'Previous eager results preserved at {archived}; FlashAttention2 will use {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    import torch
    version = torch.__version__.split('+', 1)[0].split('.')[:2]
    if (sys.version_info[:2] != (3, 12) or version != ['2', '8']
            or not str(torch.version.cuda).startswith('12.') or not torch._C._GLIBCXX_USE_CXX11_ABI):
        raise RuntimeError(
            f'The pinned wheel requires Python 3.12, Torch 2.8, CUDA 12 and CXX11 ABI=True; '
            f'got Python {sys.version_info[:2]}, Torch {torch.__version__}, '
            f'CUDA {torch.version.cuda}, ABI={torch._C._GLIBCXX_USE_CXX11_ABI}. '
            'Use the original .venvs/internvl25 interpreter.'
        )
    environment = ROOT / '.venvs/internvl2_flash'
    environment.mkdir(parents=True, exist_ok=True)
    runtime = environment / 'site-packages'
    with (environment / '.install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = environment / 'installation.json'
        if runtime.is_symlink() and not receipt.is_file():
            # setup_model.prepare exposes the model's installed packages here.
            # The linked environment is read-only. Check its version and API below.
            if runtime.resolve(strict=True) != Path(sysconfig.get_path('purelib')).resolve(strict=True):
                raise ValueError(f'Unexpected FlashAttention environment: {runtime}')
        elif not receipt.is_file():
            wheel = ROOT / '.cache/internvl2_flash_sources' / WHEEL
            if not wheel.is_file():
                raise FileNotFoundError(f'Missing pinned FlashAttention wheel. Expected {wheel} from {WHEEL_URL}')
            with wheel.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != WHEEL_SHA256:
                raise ValueError(f'FlashAttention wheel SHA256 mismatch: {wheel}')
            # This purelib/platform wheel has no .data relocation. Extract the verified
            # wheel into a private import directory, including its package metadata.
            with tempfile.TemporaryDirectory(prefix='install-', dir=environment) as work:
                staged = Path(work) / 'site-packages'
                staged.mkdir()
                with zipfile.ZipFile(wheel) as archive:
                    for info in archive.infolist():
                        path = Path(info.filename)
                        if path.is_absolute() or '..' in path.parts or '.data' in path.parts:
                            raise ValueError(f'Unsupported wheel member: {info.filename}')
                    archive.extractall(staged)
                if runtime.exists():
                    shutil.rmtree(runtime)
                staged.rename(runtime)
            receipt.write_text(json.dumps(dict(wheel=WHEEL, sha256=digest, source=WHEEL_URL,
                                              installed_at=datetime.now(timezone.utc).isoformat()), indent=2) + '\n')
            print(f'Installed verified FlashAttention2 wheel into {runtime}', flush=True)
        elif json.loads(receipt.read_text()).get('sha256') != WHEEL_SHA256:
            raise ValueError(f'Unexpected FlashAttention installation receipt: {receipt}')
    sys.path.insert(0, str(runtime))
    importlib.invalidate_caches()
    import flash_attn
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func
    if flash_attn.__version__ != '2.8.3' or not Path(flash_attn.__file__).resolve().is_relative_to(runtime.resolve()):
        raise RuntimeError(f'Unexpected FlashAttention import: {flash_attn.__version__} {flash_attn.__file__}')
    print(f'FlashAttention2 {flash_attn.__version__} import passed; Torch {torch.__version__}', flush=True)
    if args.output:
        prepare_output(args.output.resolve())


if __name__ == '__main__':
    main()
