"""Set up one method in a private workspace. Run with Python 3.10+."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / 'configs/model_assets.json').read_text())
MODELS = INDEX['models']
SCRIPTS = ('scripts', 'evaluation', 'configs', 'datasets', 'adapters')


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def spec(model, mode):
    cfg = ROOT / 'configs/environments/models' / (model + '.json')
    profile = json.loads(cfg.read_text())
    return dict(profile, observed_imports=profile['rgb_imports'], **profile['modes'][mode])


def assets(model):
    rec = MODELS[model]
    return [rec] + [INDEX['auxiliary'][k] for k in rec['auxiliary']]


def paths(item):
    return [p for p in item.get('files', []) if p.startswith('checkpoints/')]


def relative(name):
    p = Path(name)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'Unsafe manifest entry {name}')
    return p


def check_hub_metadata(item, folder):
    """LLMDet verifies the original Git blob of every non-weight file."""
    for name in item['manifest']:
        if name.endswith('.safetensors'):
            continue
        meta = folder / '.cache/huggingface/download' / relative(name + '.metadata')
        if not meta.is_file():
            raise ValueError(f'Missing Hub metadata {meta}. Preserve the .cache folder from fetch.')
        data = (folder / relative(name)).read_bytes()
        oid = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        if meta.read_text().splitlines()[:2] != [item['revision'], oid]:
            raise ValueError(f'Unexpected Hub revision or Git blob for {name}')


def validate(model, weights, sources, hashes=False):
    errors = []
    for item in assets(model):
        for file in item.get('files') or [item['target']]:
            p = weights / relative(file[12:]) if file.startswith('checkpoints/') else sources / relative(file[7:])
            record = INDEX['files'].get(file)
            if not p.exists():
                errors.append(f'Missing {p}  ({item["url"]})')
            elif record and (not p.is_file() or p.stat().st_size != record['bytes']):
                errors.append(f'Wrong file size {p}')
            elif hashes and record and digest(p) != record['sha256']:
                errors.append(f'SHA-256 mismatch {p}')
        if 'manifest' in item:
            folder = weights / relative(item['target'][12:])
            for name in item['manifest']:
                asset = folder / relative(name)
                if not asset.is_file():
                    errors.append(f'Missing {asset}')
                elif hashes and (item['target']+'/'+name not in INDEX['files']) and digest(asset) != item['manifest'][name]:
                    errors.append(f'SHA-256 mismatch {asset}')
            if item.get('require_receipt',True) and not (folder / 'integrity_verified.json').is_file():
                errors.append(f'Missing {folder}/integrity_verified.json (see fetch)')
            if item.get('verify_hub_metadata') and not errors:
                try:
                    check_hub_metadata(item, folder)
                except ValueError as exc:
                    errors.append(str(exc))
    for name, source in MODELS[model]['source'].items():
        path = sources / relative(name)
        if not path.is_dir():
            errors.append(f'Missing {path}  ({source["url"]})')
        elif source.get('commit') and (path / '.git').exists():
            got = subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'], text=True).strip()
            if got != source['commit']:
                errors.append(f'{name} requires {source["commit"]}, found {got}')
        for file, expected in source.get('patched_files',{}).items():
            changed = path/relative(file)
            if not changed.is_file() or digest(changed)!=expected:
                errors.append(f'Expected the benchmark patch {source["patch"]} for {changed}')
    if errors:
        raise SystemExit('\n'.join(dict.fromkeys(errors)))


def checkout(model, sources):
    """Fetch published upstream code into new paths. Leave existing trees alone."""
    manual = []
    for name, src in MODELS[model]['source'].items():
        dest = sources / relative(name)
        if os.path.lexists(dest):
            print('Existing source left untouched',dest)
            continue
        if not src.get('commit') or not re.fullmatch(r'https://github.com/[\w.-]+/[\w.-]+',src['url']):
            manual.append(f'{dest} from {src["url"]}')
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as d:
            repo = Path(d)/'source'
            subprocess.run(['git','init','-q',str(repo)],check=True)
            def git(*args, repo=repo):
                subprocess.run(['git','-C',str(repo),*args],check=True,env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1'))
            git('remote','add','origin',src['url'])
            git('fetch','--depth=1','origin',src['commit'])
            git('checkout','--detach','FETCH_HEAD')
            if 'patch' in src:
                git('apply','--whitespace=nowarn',str(ROOT/relative(src['patch'])))
            if model in ('groundanything', 'groundingpi'):
                from service_bundles import extract_dependency
                extract_dependency(model, repo)
            repo.rename(dest)
        print('Installed source',name,src['commit'])
    if manual:
        print('Prepare these sources manually. No exact Git checkout is recorded.')
        print('\n'.join(manual))
        return 2
    return 0


def direct_download(item,weights):
    from urllib.request import urlopen
    name = item.get('files',[item['target']])[0]
    record = INDEX['files'][name]
    target = weights / relative(name[12:])
    if os.path.lexists(target):
        print('Existing file left untouched',target)
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as t:
        file = Path(t)/'download'
        url = item['url'].replace('/blob/','/resolve/',1)
        with urlopen(url,timeout=120) as src, file.open('wb') as dst:
            shutil.copyfileobj(src,dst,length=1<<20)
        if file.stat().st_size != record['bytes'] or digest(file)!=record['sha256']:
            raise ValueError(f'Unexpected content from {url}')
        os.link(file,target)
        print('Verified file',target)



def download_modelscope(repo, revision, manifest, folder):
    """Fetch exactly the files covered by the pinned ModelScope manifest."""
    from urllib.parse import urlencode
    from urllib.request import urlopen
    for name in manifest:
        path = folder / relative(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        params = urlencode({'Revision': revision, 'FilePath': name})
        url = f'https://modelscope.cn/api/v1/models/{repo}/repo?{params}'
        with urlopen(url, timeout=120) as src, path.open('xb') as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)


def snapshot_receipts(item, folder, repo, scope=False):
    """Write the native loaders' metadata after the pinned files pass verification."""
    rev = item['revision']
    # A renamed Hub repository can have a different ID in the original
    # evaluator's protocol. Record the actual download ID in provenance.
    manifest = dict(repo=item.get('reference_repo',repo), revision=rev, sha256=item['manifest'])
    provenance = dict(repo=repo, revision=rev)
    if 'reference_repo' in item:
        provenance['reference_repo'] = item['reference_repo']
    if scope:
        manifest['source'] = 'ModelScope author-linked checkpoint'
    elif item['target'] == 'checkpoints/lenna-7b':
        protocol = ROOT/'configs/efficiency/lenna.json'
        expected = json.loads(protocol.read_text())['checkpoint_integrity']
        if any(expected[k] != v for k, v in manifest.items()):
            raise ValueError('Lenna revision or weights differ from the reference protocol')
        for name, oid in expected['metadata_git_blob_sha1'].items():
            data = (folder / relative(name)).read_bytes()
            if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() != oid:
                raise ValueError(f'Unexpected Lenna metadata file {name}')
        manifest['metadata_git_blob_sha1'] = expected['metadata_git_blob_sha1']
    elif item['target'] != 'checkpoints/vpp-llava-13b':
        manifest['selected_files'] = item.get('selected_files')
    if item['target'] == 'checkpoints/bert-base-uncased':
        provenance.update(weight_source=item['url']+'/resolve/'+rev+'/pytorch_model.bin',
                          official_weight_sha256_verified=True,
                          files={name: dict(bytes=(folder/relative(name)).stat().st_size, sha256=value)
                                 for name, value in item['manifest'].items()})
    for name, data in [('integrity_verified.json', manifest), ('download_provenance.json', provenance)]:
        with (folder/name).open('x', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
            f.write('\n')


def fetch(model, weights):
    """Download pinned Hub artifacts to a new directory without executing model code."""
    from prepare_references import fetch_references
    fetch_references(model, weights)
    manual = []
    for item in assets(model):
        if item.get('direct'):
            direct_download(item,weights)
            continue
        url = item['url']
        target = weights / relative(item['target'][12:])
        rev = item.get('revision')
        match = re.fullmatch(r'https://huggingface.co/([\w.-]+/[\w.-]+)(?:/tree/([\w.-]+)/([\w./-]+))?', url)
        scope = re.fullmatch(r'https://modelscope\.cn/models/([\w.-]+/[\w.-]+)', url)
        if match and match[2] and match[2] != rev:
            raise ValueError(f'Hub tree revision differs from the pinned revision for {target}')
        if not ((match or scope) and rev and item.get('manifest')):
            manual.append(f'{target} from {url}')
            continue
        if target.exists() or target.is_symlink():
            print('Existing asset left untouched',target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as d:
            folder = Path(d) / 'snapshot'
            files = item.get('download_files') or item.get('selected_files')
            repo = (match or scope)[1]
            if scope:
                download_modelscope(repo, rev, item['manifest'], folder)
            else:
                from huggingface_hub import snapshot_download
                # For a nested checkpoint, fetch only the named files, then
                # install the directory at the root expected by the evaluator.
                subdir = relative(match[3]) if match[3] else Path()
                if match[3]:
                    files = [(subdir / relative(f)).as_posix() for f in (files or item['manifest'])]
                snapshot_download(repo_id=repo, revision=rev, local_dir=folder, allow_patterns=files or None)
                folder = folder / subdir
            for name, expected in item['manifest'].items():
                file = folder / relative(name)
                if digest(file) != expected:
                    raise ValueError(f'Unexpected SHA-256 for {name}')
            # LLMDet reads Hub metadata for every file at the snapshot root.
            if item.get('verify_hub_metadata'):
                check_hub_metadata(item, folder)
            else:
                snapshot_receipts(item, folder, repo, bool(scope))
            folder.rename(target)
        print('Verified pinned snapshot', target)
    if manual:
        print('Prepare these assets separately')
        print('\n'.join(manual))
        print(MODELS[model]['instructions'])
        return 2
    return 0


def runtime_check(model, mode, env, sources):
    """Compare actual imported versions to the method’s RGB record on CPU."""
    cfg = spec(model, mode)
    paths = []
    for rec in cfg['observed_imports'].values():
        name = rec.get('module') or ''
        if name.startswith('vendor/'):
            paths.append(str((sources / relative(name[7:])).parent.parent))
    script = """
import importlib, json, sys
sys.path[:0] = json.loads(sys.argv[1])
requested = json.loads(sys.argv[2])
results = {'python':sys.version.split()[0]}
for name in requested:
    modname = {'pillow':'PIL','huggingface-hub':'huggingface_hub'}.get(name,name)
    try:
        results[name] = str(importlib.import_module(modname).__version__)
    except Exception as exc:
        results[name] = type(exc).__name__ + ' ' + str(exc)[:180]
print(json.dumps(results))
"""
    expected = {k:v['version'] for k,v in cfg['observed_imports'].items()}
    probe = subprocess.run([str(env/'bin/python'),'-I','-B','-c',script,
                            json.dumps(paths),json.dumps(list(expected))],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',
                                    TRANSFORMERS_OFFLINE='1'), text=True, stdout=subprocess.PIPE,check=True)
    got = json.loads(probe.stdout.splitlines()[-1])
    expected['python'] = cfg['python_patch']
    for key,version in expected.items():
        print(key, got[key], 'OK' if got[key]==version else 'expected '+version)
    return 0 if got==expected else 1


def install(model, mode, env, cfg, sources):
    """Install a single recorded dependency set. Never solve across unrelated methods."""
    if os.path.lexists(env):
        raise SystemExit('Choose a new Conda prefix. Existing installations are never modified.')
    req = ROOT/cfg['requirements']
    if hashlib.sha256(req.read_bytes()).hexdigest()[:12] != req.stem:
        raise ValueError('Changed requirements file '+str(req))
    subprocess.run(['conda','create','-y','-p',str(env),'python='+cfg['python_patch'],'pip'],check=True)
    py = str(env/'bin/python')
    pip = [py,'-m','pip','install','--no-deps']
    cuda = re.search(r'torch==[\d.]+\+(cu\d+)',req.read_text())
    extra = ['--extra-index-url','https://download.pytorch.org/whl/'+cuda[1]] if cuda else []
    # A normal dependency solve can replace the exact local versions. Keep the
    # recorded transitive packages and expose conflicts via pip check below.
    subprocess.run([*pip,*extra,'-r',str(req)],check=True)
    ext = cfg['extensions']
    for name in ('mmengine','mmcv','mmcv-full','mmdet','flash-attn'):
        if name in ext:
            subprocess.run([*pip,'--no-build-isolation',name+'=='+ext[name]],check=True)
    if model == 'moondream31':
        wheels=env/'photon-wheels'
        subprocess.run([py,'-m','pip','download','--no-deps','-d',str(wheels),
                        *[line for line in req.read_text().splitlines()
                          if line.startswith(('kestrel','moondream==','torch-c-dlpack-ext=='))]],check=True)
    if model == 'llmdet':
        subprocess.run([py,'-m','nltk.downloader','-d',str(env/'nltk_data'),
                        'punkt','averaged_perceptron_tagger','stopwords'],check=True)
    (env/'rgbt-model.json').write_text(json.dumps(dict(model=model,requirements=req.name)))
    if model in ('groundanything', 'groundingpi'):
        from service_bundles import check_service_packages
        check_service_packages(py)
        failed = False
    else:
        failed = subprocess.run([py,'-m','pip','check']).returncode
    rc = runtime_check(model,mode,env,sources)
    if failed or rc:
        print('Dependency checks failed. Inspect the diagnostics before running inference.',file=sys.stderr)
        return 1
    return 0



def detector_runtime(env, repo, model):
    # Always work on a private copy of MMDetection. Never patch site-packages.
    package = repo/'vendor'/('glip-runtime' if model == 'glip_l' else 'mmgdino-runtime')
    script = ('import importlib.util,importlib.metadata as md;'
              'print(md.version("mmdet"));print(importlib.util.find_spec("mmdet").origin)')
    version, origin = subprocess.check_output([str(env/'bin/python'),'-I','-c',script],text=True).strip().splitlines()[-2:]
    if version != '3.3.0':
        raise ValueError('The detector adapters require mmdet 3.3.0')
    package.mkdir()
    shutil.copytree(Path(origin).parent,package/'mmdet',ignore=shutil.ignore_patterns('__pycache__','.mim','configs'))
    if model == 'mmgdino_swin_l':
        patch = ROOT/'adapters/mmgdino/mmdet-3.3.0.patch'
        cmd = ['patch','--batch','-s','-p1','-i',str(patch)]
        for flag in ('-N','-R'):
            if subprocess.run(cmd+[flag,'--dry-run'],cwd=package,capture_output=True).returncode == 0:
                if flag == '-N':
                    subprocess.run(cmd+[flag],cwd=package,check=True)
                return
        raise ValueError('Unexpected MMDetection sources. Use stock 3.3.0.')


def link(target, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.symlink_to(target)


def lion_view(weights, checkpoints):
    # Keep the user's downloaded checkpoint directory immutable.
    key = 'lion-flant5-xxl'
    ram = INDEX['auxiliary']['ram']
    name = ram['target']
    expected = INDEX['files'][name]['sha256']
    if digest(weights / relative(name[12:])) != expected:
        raise ValueError('LION RAM checkpoint digest mismatch')
    folder = checkpoints / key
    folder.mkdir(parents=True)
    for file in (weights / key).iterdir():
        if file.name != 'ram_provenance.json':
            link(file, folder / file.name)
    record = dict(repo=ram['url'].split('/spaces/')[1].split('/blob/')[0],
                  revision=ram['revision'], sha256=expected)
    (folder / 'ram_provenance.json').write_text(json.dumps(record, indent=2)+'\n')


def auxiliary_view(key, items, weights, checkpoints):
    """Expose verified auxiliary files and native receipts without editing shared weights."""
    for item in items:
        name = item.get('files', [item['target']])[0]
        if not name.startswith(f'checkpoints/{key}/'):
            continue
        src = weights/relative(name[12:])
        record = INDEX['files'][name]
        if digest(src) != record['sha256']:
            raise ValueError(f'Unexpected auxiliary checkpoint {name}')
        dst = checkpoints/relative(name[12:])
        link(src, dst)
        receipt = (dst.parent/'provenance.json' if key == 'upn-large'
                   else dst.with_suffix('.pth.integrity.json'))
        previous = src.parent/receipt.name
        if previous.is_file():
            if json.loads(previous.read_text())['sha256'] != record['sha256']:
                raise ValueError(f'Inconsistent provenance for {name}')
            link(previous, receipt)
        else:
            info = dict(url=item['url'], size=record['bytes'], sha256=record['sha256'])
            receipt.write_text(json.dumps(info, indent=2)+'\n')


def source_view(model, sources, project):
    for name, spec in MODELS[model]['source'].items():
        checkout = sources / relative(name)
        dest = project/'vendor'/name
        if name not in ('Groma','rex_omni'):
            link(checkout, dest)
            continue
        # Rex-Omni publishes a repository containing a Python package of the same name.
        package = checkout/name if name == 'rex_omni' and (checkout/name/'__init__.py').is_file() else checkout
        if name == 'rex_omni' and not (package/'__init__.py').is_file():
            raise ValueError('Rex-Omni package is missing from '+str(checkout))
        if (package/'PROVENANCE.json').is_file():
            link(package, dest)
            continue
        if not (checkout/'.git').exists():
            raise ValueError(f'Use a pinned Git checkout or provide {package}/PROVENANCE.json')
        dest.mkdir()
        for file in package.iterdir():
            link(file, dest/file.name)
        rev = 'revision' if name == 'Groma' else 'commit'
        receipt = {'repository':spec['url'], rev:spec['commit']}
        (dest/'PROVENANCE.json').write_text(json.dumps(receipt, indent=2)+'\n')


def efficiency_references(model):
    """Return literal native RGB run paths used by this efficiency script."""
    # These scripts only declare the old path or record its name as metadata.
    if model in ('rexomni','mmgdino_swin_l','rexseek','shikra','sphinx','treevgr'):
        return []
    name = {'qwen35':'qwen35_9b', 'qwen3vl':'qwen3vl_8b'}.get(model, model)
    source = ROOT/'scripts'/f'evaluate_{name}_rgb_efficiency.py'
    paths = re.findall(r'\bruns/custom_official_rgb/[\w.-]+/(?:full_aligned|full)\b', source.read_text())
    return sorted(set(paths))


def attach_prior_runs(project, model, mode, rgb_runs=None, thermal_runs=None, rgb_run_id=None):
    """Only expose this method's native input histories, never redirect current outputs."""
    if rgb_run_id is not None and (not rgb_runs or mode != 'efficiency' or
            not re.fullmatch(r'\d{8}T\d{6}Z_[\w.-]+', rgb_run_id) or
            efficiency_references(model) != [f'runs/custom_official_rgb/{model}/full']):
        raise ValueError('Use --rgb-run-id with --rgb-runs for a timestamped native RGB efficiency reference')
    aliases = {model}
    if model == 'llmdet':
        aliases.add('llmdet_rec')
    for channel, root in [('rgb', rgb_runs), ('t', thermal_runs)]:
        if root is None:
            continue
        if mode != 'rgbt' and (mode != 'efficiency' or channel != 'rgb'):
            raise ValueError(f'Cannot attach {channel} history to {mode}')
        root = root.resolve(strict=True)
        linked = []
        for alias in sorted(aliases):
            model_dir = root / f'custom_official_{channel}' / alias
            history = model_dir / (rgb_run_id or 'full')
            if not rgb_run_id and (not history.is_dir() or not any(history.iterdir())):
                # Earlier workspaces may store this result outside the standard tree.
                if model in ('deepeyes', 'groundinggpt', 'keye15'):
                    history = root / 'non_qwen_rec_alignment_20261114' / channel / alias / 'full'
                elif model in ('cogvlm', 'groma') or model.startswith('qwen'):
                    history = model_dir / 'full_aligned'
            sources = {'full': history}
            if model == 'chatrex':
                sources['full_aligned'] = model_dir / 'full_aligned'
            for name, history in sources.items():
                if not history.is_dir() or not any(history.rglob('*.json')):
                    continue
                dst = project / 'runs' / f'custom_official_{channel}' / alias / name
                link(history.resolve(strict=True), dst)
                if model == 'egm8b' and mode == 'efficiency':
                    server = history.with_suffix('.server_info.json')
                    link(server.resolve(strict=True), dst.with_suffix('.server_info.json'))
                linked.append(str(history.relative_to(root)))
        if not linked:
            raise ValueError(f'No native {channel} history for {model} under {root}. '
                             'Provide the original runs directory including its JSON metadata.')
        print('Linked prior run directories:', ', '.join(linked))


def prepare(args, cfg, weights, sources, env):
    from prepare_data import inventory, prepare as data_view
    from prepare_workspace import VG, PROJECT, ferret_view
    dest = args.dest.resolve()
    source = args.dataset_root.resolve(strict=True)
    if os.path.lexists(args.dest) or any(dest.is_relative_to(x) for x in (ROOT,env,weights,sources,source)):
        raise ValueError('Use a fresh destination outside the checkout, environment and inputs')
    receipt = env/'rgbt-model.json'
    if receipt.exists() and json.loads(receipt.read_text()) != dict(model=args.model,requirements=Path(cfg['requirements']).name):
        raise ValueError('The selected prefix belongs to a different model or dependency set')
    validate(args.model,weights,sources,args.hashes)
    py = env/'bin/python'
    version = subprocess.check_output([str(py),'-I','-c','import sys;print("%d.%d"%sys.version_info[:2])'],text=True).strip()
    site = env/'lib'/('python'+version)/'site-packages'
    if version != cfg['python'] or not site.is_dir() or not (env/'lib'/('python'+version)/'os.py').is_file():
        raise ValueError('Provide a standalone Python '+cfg['python']+' prefix, e.g. the Conda prefix created by install')
    owners = inventory(source)
    dest.mkdir(parents=True)
    project = dest/PROJECT
    try:
        project.mkdir(parents=True)
        for name in SCRIPTS:
            shutil.copytree(ROOT/name,project/name,ignore=shutil.ignore_patterns('__pycache__','wheels','*.whl'))
        shutil.copyfile(ROOT/'run.py',project/'run.py')
        # The isolated model prefix is exposed under the aliases used by this
        # method. Alias names are internal to this disposable workspace.
        prefix = dest/'miniconda3/envs'
        for name in ('GLIP','GroundingDINO','GroundingAnything','pytorch2.3.1'):
            link(env,prefix/name)
        for name in set(cfg['package_views']):
            alias = project/'.venvs'/relative(name)
            if name == 'llmdet_rec_packages':
                link(site,alias)
                continue
            for sub in ('bin','lib','include','share'):
                if (env/sub).is_dir():
                    link(env/sub,alias/sub)
            for sub in ('runtime','karl_runtime','site','site-packages'):
                link(site,alias/sub)
        # These two bootstraps read two absolute paths from a .pth file.
        # Generate the file inside the disposable workspace only.
        if args.mode=='efficiency' and args.model in ('migician','minicpm45'):
            alias = project/'.venvs'/args.model
            (alias/'lib').unlink()
            binder = alias/'lib'/('python'+version)/'site-packages'
            binder.mkdir(parents=True)
            slots = [project/'.venvs'/part for part in ('_deps_first','_deps_second')]
            link(site,slots[0])
            slots[1].mkdir()
            name = 'verified_runtime.pth' if args.model=='migician' else 'shared_runtime.pth'
            (binder/name).write_text(''.join(str(p)+'\n' for p in slots))
        (project/'vendor').mkdir()
        source_view(args.model, sources, project)
        if args.model in ('glip_l','mmgdino_swin_l'):
            detector_runtime(env,project,args.model)
        if args.model == 'moondream31':
            wheels=env/'photon-wheels'
            if args.mode=='efficiency' or wheels.is_dir():
                link(wheels.resolve(strict=True),project/'.cache/moondream31/wheels')
        if args.model == 'llmdet':
            nltk = args.nltk_data or env/'nltk_data'
            link(nltk.resolve(strict=True),project/'.cache/llmdet_rec/nltk_data')
        for key in {relative(a['target'][12:]).parts[0] for a in assets(args.model)}:
            if key == 'ferret-13b':
                ferret_view(weights / key, project / 'checkpoints')
            elif key in ('upn-large','groundinggpt-aux'):
                auxiliary_view(key, assets(args.model), weights, project/'checkpoints')
            elif key == 'lion-flant5-xxl':
                lion_view(weights, project / 'checkpoints')
            elif key != 'ufo-internvl25-rec':
                link(weights/key,project/'checkpoints'/key)
        if args.model=='ufo':
            base = 'ufo-internvl25-rec'
            for name in (weights/base).iterdir():
                if name.name!='base':
                    link(name,project/'checkpoints'/base/name.name)
            folder = project/'checkpoints'/base/'base'
            if (weights/base/'base').is_dir():
                for file in (weights/base/'base').iterdir():
                    if not file.is_symlink():
                        link(file,folder/file.name)
            for file in (weights/'internvl2_5-8b').iterdir():
                if not (folder/file.name).exists():
                    link(file,folder/file.name)
        from prepare_references import attach
        attach(project, weights, args.model, args.mode)
        data_view(source,project.parent/VG,owners)
        link(project/'run.py',dest/'run.py')
        (project/'runs').mkdir(exist_ok=True)
        attach_prior_runs(project, args.model, args.mode, args.rgb_runs, args.thermal_runs, args.rgb_run_id)
        if args.mode == 'efficiency' and args.model != 'ape':
            for path in efficiency_references(args.model):
                if args.model == 'chatrex' and path.endswith('/full_aligned'):
                    continue  # Only original union-box runs need the offline alignment.
                if not (project/path).is_dir():
                    print('Efficiency script references', path, '(missing). See docs/model-setup.md for --rgb-runs.')
        link(project/'runs',dest/'runs')
        (dest/'selection.json').write_text(json.dumps(dict(model=args.model,mode=args.mode),indent=2)+'\n')
    except BaseException:
        shutil.rmtree(dest)
        raise
    print('Workspace ready',dest)
    print('Run from this directory with the control Python used to create it.')
    flags = ['--', '--splits', 'val', 'test', 'testA', 'testB', 'testC'] if args.model=='internvl3' and args.mode!='efficiency' else []
    print('python run.py',args.model,args.mode,'--dry-run',*flags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=list(MODELS))
    p.add_argument('action',choices=('show','install','doctor','sources','fetch','bundle','check','prepare'),nargs='?',default='show')
    p.add_argument('--mode',choices=('rgb','t','rgbt','efficiency'),default='rgb')
    p.add_argument('--dataset-root', '--vg', type=Path, help='Directory containing the extracted annotations and image_data/')
    for n in ('env','weights','sources','dest','nltk-data'):
        p.add_argument('--'+n,type=Path)
    p.add_argument('--rgb-runs', type=Path, help='Prior native RGB runs directory for efficiency or RGB-T')
    p.add_argument('--rgb-run-id', help='Explicit timestamped native RGB run to expose as full for efficiency')
    p.add_argument('--thermal-runs', type=Path, help='Prior native thermal runs directory for RGB-T')
    p.add_argument('--hashes',action='store_true',help='Read all weight bytes and check the published SHA-256 digests')
    args = p.parse_args()
    if args.action != 'prepare' and (args.rgb_runs or args.thermal_runs or args.rgb_run_id):
        p.error('Prior runs can only be attached during prepare')
    model = args.model
    cfg = spec(model,args.mode)
    for key in {'doctor':['env'],'sources':['sources'],'install':['env'],'fetch':['weights'],'bundle':['weights','sources','env'],'prepare':['dest','dataset_root','env','weights'],'check':['weights']}.get(args.action,[]):
        if getattr(args,key) is None:
            p.error('--'+key.replace('_', '-')+' is required')
    weights = (args.weights or ROOT/'checkpoints').resolve()
    sources = (args.sources or ROOT/'vendor').resolve()
    if args.action in ('check','prepare') and MODELS[model]['source'] and not args.sources:
        p.error('Specify --sources for this method')
    if args.action=='show':
        print(model,'Python',cfg['python_patch'],cfg['requirements'])
        print('RGB package versions', {k:v['version'] for k,v in cfg['observed_imports'].items()})
        print('Compiled extensions and detector packages',cfg['extensions'])
        if cfg['additional_packages']:
            print('Additional packages for the other modes',', '.join(cfg['additional_packages']))
        for a in assets(model):
            print(a['target'],a['url'],a.get('revision',''))
            for f in a.get('files',[]):print('  ',f)
        for name,s in MODELS[model]['source'].items():print('vendor/'+name,s['url'],s.get('commit',''))
        if MODELS[model]['instructions']:print(MODELS[model]['instructions'])
        if args.mode == 'efficiency':
            for path in efficiency_references(model):
                role = 'Optional post-run comparison' if model == 'ape' else 'RGB run referenced by efficiency script'
                if model == 'chatrex' and path.endswith('/full_aligned'):
                    role = 'Only for original ChatRex union-box runs'
                print(role, path)
    elif args.action=='install':
        return install(model,args.mode,args.env.resolve(),cfg,sources)
    elif args.action=='doctor':
        return runtime_check(model,args.mode,args.env.resolve(strict=True),sources)
    elif args.action=='sources':return checkout(model,sources)
    elif args.action=='fetch':return fetch(model,weights)
    elif args.action=='bundle':
        from service_bundles import build
        build(model, MODELS[model], weights, sources, args.env.resolve(strict=True), digest)
        validate(model,weights,sources,True)
        print('Verified the native service bundle and original weights.')
    elif args.action=='check':
        validate(model,weights,sources,args.hashes)
        print('Found expected asset paths and sizes.' if not args.hashes else 'Verified weight sizes and hashes.')
    else:prepare(args,cfg,weights,sources,args.env.resolve(strict=True))


if __name__=='__main__':
    sys.exit(main())

