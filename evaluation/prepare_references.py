"""Verify upstream reference files used by native evaluation integrity checks."""
import hashlib
from pathlib import Path
import tempfile
import urllib.request

FILES = {
    'ioupd': {'ioupd_zenith_sources/README.md': 'checkpoints/iou-pd/README.md'},
    'youtuvl': {'youtuvl_zenith_sources/demo.py': 'vendor/YoutuVL_zenith/demo/demo.py'},
    'kosmos2': {'kosmos2_rgbt_adaptation_20261117/official_modeling_kosmos2.py':
                '.venvs/kosmos2/lib/python3.10/site-packages/transformers/models/kosmos2/modeling_kosmos2.py'},
    'onevision2': {
        'onevision2_zenith_sources/eval_lmms_eval__tasks__refcoco__utils_rec.py':
        'https://raw.githubusercontent.com/EvolvingLMMs-Lab/lmms-eval/3997a60cb8e79d9341ac1e4a286f0bb739bcc779/lmms_eval/tasks/refcoco/utils_rec.py',
        'onevision2_zenith_sources/quantize_bbox_to_1000.py':
        'https://raw.githubusercontent.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/977cef6d3ce15be261f0b311e5c95ff5fd4796fd/tools/data_preprocess/quantize_bbox_to_1000.py',
    }
}
DIGESTS = {'ioupd_zenith_sources/README.md': '2a552cc8d02de86dca66d21178d8e4823cf82be8592aed8d3e67680a0fc10bee',
 'kosmos2_rgbt_adaptation_20261117/official_modeling_kosmos2.py': '2dcf796afcebc2eafec6eab76f8cdcb52910b7dc91bbc5e2ad7b0294a1d3da42',
 'onevision2_zenith_sources/eval_lmms_eval__tasks__refcoco__utils_rec.py': '7826aa20c976507c5c262f2be13aac2c355d50f13317ab24344b0d9f6a3bb560',
 'onevision2_zenith_sources/quantize_bbox_to_1000.py': '22a31a4feab6e69f7125f695a9114cf5ed2d1d697d6c0d58b3d71814a34646e3',
 'youtuvl_zenith_sources/demo.py': 'd159d7ee9a2158419090b911a63963e6212a40f22f372610a4486168423634ef'}  # Upstream bytes in the original benchmark.


def verify(path, name):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f'Upstream reference mismatch for {path}')


def fetch_references(model, weights):
    for name, source in FILES.get(model, {}).items():
        if not source.startswith('https://'):
            continue
        target = weights / '.references' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                file = Path(tmp) / 'source'
                with urllib.request.urlopen(source, timeout=60) as stream:
                    file.write_bytes(stream.read(2 << 20))
                verify(file, name)
                file.rename(target)
        verify(target, name)


def attach(project, weights, model=None, mode=None, legacy=None):
    # Griffon stores the upstream tower name in its Gemma config.
    if model in (None, 'griffong'):
        tower = project / 'checkpoints/griffon-clip-1022'
        alias = project / 'checkpoints/clip-vit-large-patch14-336_to_1022'
        if tower.is_dir():
            if alias.is_symlink() or alias.exists():
                if not alias.exists() or not alias.samefile(tower):
                    raise ValueError(f'Conflicting Griffon vision tower at {alias}')
            else:
                alias.symlink_to(tower.name, target_is_directory=True)
    # Some upstream constructors look up the original Hub ID before
    # their image processor can be pointed at the supplied local weights.
    for name in ('clip-vit-large-patch14', 'clip-vit-large-patch14-336'):
        source = project / 'checkpoints' / name
        alias = project / 'openai' / name
        if source.is_dir() and not alias.exists():
            alias.parent.mkdir(exist_ok=True)
            alias.symlink_to(source)
    for owner, refs in FILES.items():
        if model and model != owner:
            continue
        if owner == 'kosmos2' and mode and mode != 'rgbt':
            continue
        for name, source in refs.items():
            target = project / 'configs/references' / owner / Path(name).name
            if target.is_file():
                verify(target, name)
                continue
            path = weights / '.references' / name if source.startswith('https://') else project / source
            if legacy and not path.is_file():
                path = legacy / 'reports' / name
            if not path.is_file():
                if model:
                    raise FileNotFoundError(f'{owner} needs {path}. See evaluation/prepare_references.py and run fetch.')
                print(f'Optional {owner} reference unavailable at {path}')
                continue
            verify(path, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)

