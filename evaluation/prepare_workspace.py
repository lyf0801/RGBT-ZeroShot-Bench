"""Prepare a separate inference checkout using existing, trusted Linux assets."""
import argparse
from collections import Counter
from functools import lru_cache
import os
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from prepare_data import inventory, link, prepare

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path('RGBTGrounding/RGBT-ZeroShot-Bench')
VG = Path('dataset_and_pretrain_model/datasets/VG')


def project_path(path, repo):
    """Preserve the full suffix of a moved package or vendor path."""
    parts = Path(path).parts
    for marker in ('.venvs', 'vendor', 'checkpoints'):
        if marker in parts:
            suffix = parts[parts.index(marker):]
            if '..' not in suffix:
                return repo.joinpath(*suffix)
    return None


def package_view(src, dst, repo, counts):
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.name == '__pycache__':
            continue
        alias = dst / item.name
        if item.suffix == '.pth' and item.is_file():
            # Support plain search paths and the site.addsitedir form used by
            # the launchers. Do not execute .pth files during preparation.
            def relocate(match):
                target = project_path(match[0], repo)
                if target is None:
                    return match[0]
                counts['package search paths'] += 1
                return str(target)
            text = item.read_text()
            alias.write_text(re.sub(r"""(?:^|(?<=['"]))/[^'"\n]+?/(?:\.venvs|vendor)/[^'"\n]+""",
                                    relocate, text, flags=re.MULTILINE))
            continue
        target = item
        if item.is_symlink():
            raw = os.readlink(item)
            if os.path.isabs(raw) and not item.exists():
                mapped = project_path(raw, repo)
                if mapped is not None:
                    target = mapped
                    counts['package links'] += 1
        link(target, alias)


@lru_cache(None)
def python_version(executable):
    return subprocess.check_output([str(executable), '-I', '-S', '-c',
                                    'import platform;print(platform.python_version())'],
                                   text=True, timeout=20).strip()


def environment_views(envs, repo, conda):
    """Relocate Conda-backed venv references without editing any installed file."""
    base = repo / '.venvs'
    base.mkdir()
    counts = Counter()
    for src in sorted(envs.iterdir()):
        dst = base / src.name
        cfg = src / 'pyvenv.cfg'
        # Generated dependency views and their lock files belong to each
        # checkout. Sharing them can write through to the source environments.
        if src.name.endswith(('_rgbt_dependencies', '_rgb_efficiency_runtime')) or src.name in (
                'qwen_rgbt_aligned', 'wedetect_rgbt_zenith'):
            continue
        if src.name == 'internvl2_flash':
            # The installer owns its lock and any newly extracted directory.
            dst.mkdir()
            if (src / 'installation.json').is_file() and (src / 'site-packages').is_dir():
                for name in ('installation.json', 'site-packages'):
                    link(src / name, dst / name)
            continue
        if not cfg.is_file():
            link(src, dst)
            continue
        settings = dict(line.split(' = ', 1) for line in cfg.read_text().splitlines() if ' = ' in line)
        home = Path(settings.get('home', ''))
        if home.name != 'bin' or home.parent.parent.name != 'envs':
            # Keep other environment managers intact. The runtime check will
            # flag missing interpreters if a launcher actually selects one.
            link(src, dst)
            continue
        version = settings['version']
        tag = 'python' + '.'.join(version.split('.')[:2])
        new_home = conda / 'envs' / home.parent.name / 'bin'
        binary = new_home / tag
        if not binary.is_file() or python_version(binary) != version:
            raise ValueError(f'{src.name} requires {binary} at version {version}')
        if not (src / 'bin/python').exists():
            counts['broken interpreter links'] += 1
        (dst / 'bin').mkdir(parents=True)
        (dst / 'pyvenv.cfg').write_text(
            f'home = {new_home}\ninclude-system-site-packages = '
            f'{settings["include-system-site-packages"]}\nversion = {version}\n')
        for name in ('python', 'python3', tag):
            link(binary, dst / 'bin' / name)
        for entry in (src / 'bin').iterdir():
            if entry.name not in ('python', 'python3', tag):
                link(entry, dst / 'bin' / entry.name)
        for entry in src.iterdir():
            if entry.name in ('bin', 'lib', 'pyvenv.cfg'):
                continue
            if entry.name == 'runtime' and entry.is_dir():
                package_view(entry, dst / 'runtime', repo, counts)
            elif entry.name == 'lib64' and entry.is_symlink():
                link(dst / 'lib', dst / 'lib64')
            else:
                link(entry, dst / entry.name)
        site = Path('lib') / tag / 'site-packages'
        if (src / site).is_dir():
            package_view(src / site, dst / site, repo, counts)
        counts['environment views'] += 1
    print('Prepared', ', '.join(f'{n} {key}' for key, n in counts.items()), flush=True)


SAM_SHA256 = 'a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e'


def ferret_view(source, checkpoint_dir):
    """Rebind the CLIP path in a private config and share the merged weights."""
    dest = checkpoint_dir / 'ferret-13b'
    cfg = json.loads((source / 'config.json').read_text())
    clip = checkpoint_dir / 'clip-vit-large-patch14-336'
    if Path(cfg['mm_vision_tower']).name != clip.name:
        raise ValueError('Expected Ferret with the CLIP ViT-L/14 336 vision tower')
    cfg['mm_vision_tower'] = str(clip.absolute())
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    for f in source.iterdir():
        if f.name != 'config.json' and f.is_file():
            (dest / f.name).symlink_to(f.resolve(strict=True))
    link(dest, checkpoint_dir / 'ferret-13b-t-zenith')


def asset_views(assets, repo, sam):
    # Only split paths that need local links. Keep the remaining trees
    # intact, including the upstream repositories used for revision checks.
    branches = {'vendor', 'checkpoints', 'vendor/GroundAnything',
                'vendor/GroundAnything/weights', 'vendor/GroundAnything/weights/base_model_custom',
                'vendor/VPP-LLaVA/openai', 'vendor/VPP-LLaVA/llava/model/multimodal_encoder/detr_queries/checkpoints',
                'vendor/APE/ape/model_zoo', 'vendor/detectron2/detectron2/model_zoo',
                'vendor/detrex/detrex/config', 'checkpoints/groundinggpt-aux'}
    unpack = {base for branch in branches for base in (Path(branch), *Path(branch).parents)}
    fixed = []
    def mirror(relative):
        (repo / relative).mkdir()
        for item in (assets / relative).iterdir():
            part = relative / item.name
            alias = repo / part
            if (part == Path('checkpoints/clip-vit-large-patch14-336_to_1022') and
                    (assets / 'checkpoints/griffon-clip-1022').is_dir()):
                continue  # Reconnect this alias inside the new workspace.
            if part == Path('checkpoints/ferret-13b') and (item/'config.json').is_file():
                ferret_view(item, repo / 'checkpoints')
                continue
            if (part == Path('checkpoints/ferret-13b-t-zenith') and
                    (assets / 'checkpoints/ferret-13b/config.json').is_file()):
                continue
            if part == Path('vendor/GroundAnything/outputs'):
                alias.mkdir()
                continue
            if item.is_dir() and (part in unpack or (
                    'groundinggpt-aux' in part.parts and not item.is_symlink())):
                mirror(part)
                continue
            target = item
            if item.is_symlink() and not item.exists():
                moved = project_path(item.readlink(), repo)
                if moved is not None and (assets / moved.relative_to(repo)).exists():
                    target = moved
                    fixed.append(alias)
            link(target, alias)
    mirror(Path('checkpoints'))
    mirror(Path('vendor'))
    for path in fixed:
        path.resolve(strict=True)
    print(f'Reconnected {len(fixed)} upstream asset links')
    target = repo / 'checkpoints/sam/sam_vit_h_4b8939.pth'
    if sam:
        sam = sam.resolve(strict=True)
        if (target.parent.is_symlink() or target.parent.exists()) and not (
                target.exists() and target.samefile(sam)):
            raise ValueError('Use the existing checkpoints/sam directory or a separate SAM file')
        if not target.exists():
            target.parent.mkdir()
            link(sam, target)
    if target.is_file():
        digest = hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b''):
                digest.update(chunk)
        if digest.hexdigest() != SAM_SHA256:
            raise ValueError('NExT-Chat SAM file differs from the evaluated checkpoint')
        print('Verified the NExT-Chat SAM checkpoint')
    else:
        print('NExT-Chat requires sam_vit_h_4b8939.pth. Supply --sam to use this model.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True, help='New inference workspace')
    parser.add_argument('--assets', type=Path, required=True, help='Parent of .venvs, vendor and checkpoints')
    parser.add_argument('--conda', type=Path, required=True, help='Existing Conda installation')
    parser.add_argument('--source', type=Path, required=True, help='Directory containing the extracted annotations and image_data/')
    parser.add_argument('--sam', type=Path, help='NExT-Chat SAM ViT-H auxiliary checkpoint')
    parser.add_argument('--baselines', type=Path, help='Optional legacy source of the GLIP-L checkpoint')
    args = parser.parse_args()
    assets, conda, source = (p.resolve(strict=True) for p in (args.assets, args.conda, args.source))
    dest = args.destination.resolve()
    if os.path.lexists(args.destination) or any(dest.is_relative_to(p) for p in (ROOT, source, conda, assets)):
        parser.error('Use a new workspace outside the checkout and asset directories')
    if any(ch in str(dest) for ch in (':', "'", '"', '\n')):
        parser.error('Avoid quotes, colons and line breaks in the workspace path')
    for path in (assets/'.venvs', assets/'vendor', assets/'checkpoints', conda/'envs'):
        if not path.is_dir():
            parser.error(f'Missing directory {path}')
    owners = inventory(source)
    dest.mkdir(parents=True, exist_ok=False)
    repo = dest / PROJECT
    try:
        repo.mkdir(parents=True)
        for sub in ('scripts', 'adapters', 'evaluation', 'configs', 'datasets'):
            shutil.copytree(ROOT / sub, repo / sub, ignore=shutil.ignore_patterns('__pycache__', '*.whl', 'wheels'))
        shutil.copyfile(ROOT / 'run.py', repo / 'run.py')
        link(conda, dest / 'miniconda3')
        asset_views(assets, repo, args.sam)
        if args.baselines:
            weights = 'glip_l_mmdet-abfe026b.pth'
            if not (repo / 'checkpoints' / weights).exists():
                link((args.baselines / 'GLIP_baseline/checkpoints' / weights).resolve(strict=True), repo / 'checkpoints' / weights)
        for wheel in (assets / 'reports/internvl2_flash_sources').glob('flash_attn-*.whl'):
            target = repo / '.cache/internvl2_flash_sources' / wheel.name
            target.parent.mkdir(parents=True, exist_ok=True)
            link(wheel, target)
        wheels = Path('.cache/moondream31/wheels')
        legacy_wheels = assets / 'reports/moondream31_zenith_sources/wheels'
        if legacy_wheels.is_dir():
            (repo / wheels).parent.mkdir(parents=True, exist_ok=True)
            link(legacy_wheels, repo / wheels)
        nltk = Path('.cache/llmdet_rec/nltk_data')
        if (assets / nltk).is_dir():
            (repo / nltk).parent.mkdir(parents=True, exist_ok=True)
            link(assets / nltk, repo / nltk)
        environment_views(assets / '.venvs', repo, conda)
        from prepare_references import attach
        attach(repo, assets / "checkpoints", legacy=assets)
        prepare(source, repo.parent / VG, owners)
    except BaseException:
        # Only clean up the fresh directory created by this invocation.
        shutil.rmtree(dest)
        raise
    print(f'Prepared {len(owners)} image pairs. Run the inference checks from {repo}')


if __name__ == '__main__':
    main()
