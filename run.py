"""Inspect or invoke one of the native evaluation launchers."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODES = ('rgb', 't', 'rgbt', 'efficiency')


def check_paths():
    """Flag literal user or storage mount prefixes in release sources."""
    local = re.compile(rb'/(?:home|root|mnt|tos)/[A-Za-z0-9_.-]+/')
    paths = [ROOT / 'run.py']
    for folder in ('scripts', 'adapters', 'evaluation', 'configs', 'datasets'):
        paths.extend(p for p in (ROOT / folder).rglob('*')
                     if p.suffix in ('.py', '.sh', '.yaml', '.yml', '.json', '.txt', '.patch'))
    for source in paths:
        content = source.read_bytes()
        hit = local.search(content)
        if hit:
            line = content.count(b'\n', 0, hit.start()) + 1
            raise ValueError(f'Hard-coded local path in {source.relative_to(ROOT)}:{line}')
    return len(paths)


def check_result_names(folder, models):
    """Verify the display names in the public CSVs when the release tables are present."""
    if not folder.is_dir():  # Prepared inference workspaces omit the release tables.
        return
    names = {slug: model['name'] for slug, model in models.items()}
    for table in ('predictions', 'fine_grained', 'rgb', 'thermal', 'rgbt', 'efficiency'):
        path = folder / f'{table}.csv'
        seen = set()
        with path.open(encoding='utf-8', newline='') as stream:
            for line, row in enumerate(csv.DictReader(stream), 2):
                slug = row['slug']
                if slug not in names or row.get('method') != names[slug]:
                    raise ValueError(f'{path.name} line {line} has an inconsistent model name for {slug}')
                seen.add(slug)
        if seen != names.keys():
            raise ValueError(f'{path.name} is missing {sorted(names.keys() - seen)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('model', nargs='?')
    parser.add_argument('mode', nargs='?', choices=MODES)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check launchers, environments and result names without inference')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Run only RGB RefFLIR test index 0 in a fresh directory')
    # Arguments after a literal separator belong only to the native evaluator.
    argv = sys.argv[1:]
    stop = argv.index('--') if '--' in argv else len(argv)
    # Retain the split option used in earlier versions of the inference guide.
    parser.add_argument('--splits', nargs='+', choices=('train','val','test','testA','testB','testC'))
    args = parser.parse_args(argv[:stop])
    rest = argv[stop+1:]
    if args.splits:
        if args.mode == 'efficiency' or any(x.split('=',1)[0] == '--splits' for x in rest):
            parser.error('Use --splits once, for accuracy evaluation only')
        rest = ['--splits', *args.splits, *rest]
    registry = json.loads((ROOT/'configs/launchers.json').read_text())
    if args.list:
        print('\n'.join(registry))
        return
    if args.check:
        from evaluation.check_environments import check as check_environments
        check_environments(ROOT)
        scanned = check_paths()
        if len(registry) != 76:
            raise ValueError('Incomplete model registry')
        from evaluation.smoke import plan, REFERENCE
        assets = json.loads((ROOT/'configs/model_assets.json').read_text())
        if set(assets['models']) != set(registry) or set(REFERENCE['predictions']) != set(registry):
            raise ValueError('Incomplete asset or reference index')
        check_result_names(ROOT / 'results', assets['models'])
        for slug, modes in registry.items():
            plan(slug,modes['rgb'],'smoke_check')
            profile = json.loads((ROOT/'configs/environments/models'/f'{slug}.json').read_text())
            if set(profile['modes']) != set(MODES) or profile['id'] != slug:
                raise ValueError('Invalid environment profile '+slug)
            if set(modes) != set(MODES):
                raise ValueError(slug)
            protocol = json.loads((ROOT/'configs/protocols'/f'{slug}.json').read_text())
            if set(protocol) != set(MODES):
                raise ValueError(f'Incomplete protocol for {slug}')
            for cmd in modes.values():
                if not (ROOT/cmd[0]).is_file():
                    raise FileNotFoundError(cmd[0])
        manifest = json.loads((ROOT/'configs/verification_files.json').read_text())
        checked = 0
        files = manifest['files']
        if not set(manifest['archived']).issubset(files):
            raise ValueError('Archived checksum without a release file')
        for rel, expected in files.items():
            if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != expected:
                raise ValueError(f'Release checksum mismatch for {rel}')
            checked += 1
        embedded = 0
        for shell in (ROOT/'scripts').rglob('*.sh'):
            subprocess.run(['bash', '-n', str(shell)], check=True)
            for match in re.finditer(r"<<\s*'PY'[^\n]*\n(.*?)^PY\s*$", shell.read_text(), re.M | re.S):
                compile(match[1], str(shell), 'exec')
                embedded += 1
        for sub in ('scripts', 'adapters', 'datasets', 'evaluation'):
            for source in (ROOT/sub).rglob('*.py'):
                compile(source.read_bytes(), str(source), 'exec')
        print(f'Checked {len(registry)*len(MODES)} launcher entries, {checked} pinned files, '
              f'{scanned} sources for local paths and syntax including {embedded} embedded Python blocks')
        return
    if args.model not in registry or not args.mode:
        parser.error('Select MODEL MODE or use --list to inspect model IDs')
    selection = ROOT.parents[1] / 'selection.json'
    layouts = {('RGBTGrounding','RGBT-ZeroShot-Bench'), ('work','bench')}
    if (ROOT.parent.name, ROOT.name) in layouts and selection.is_file():
        if json.loads(selection.read_text()) != dict(model=args.model, mode=args.mode):
            parser.error('This workspace was prepared for a different model or mode')
    if args.smoke:
        if args.mode!='rgb' or rest:
            parser.error('Use MODEL rgb --smoke without native flags')
        from evaluation.smoke import run
        return run(args.model,registry[args.model]['rgb'],args.dry_run)
    command = ['bash', *registry[args.model][args.mode], *rest]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    os.chdir(ROOT)
    os.environ['PROJECT_ROOT'] = str(ROOT)
    os.environ['ZENITH_HOME'] = str(ROOT.parents[1])
    if args.mode != 'efficiency':
        os.environ.setdefault('TASK_RUN_ID', 'full')
    os.execvp('bash', command)


if __name__ == '__main__':
    main()
