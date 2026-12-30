"""Exercise the real dispatcher and Bash wrappers in disposable CPU-only checkouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\nset -eu\n' + body + '\n')
    path.chmod(0o755)


def fixture(workspace, runtime=False):
    repo = workspace / 'RGBTGrounding' / 'renamed-checkout'
    repo.mkdir(parents=True)
    shutil.copyfile(ROOT / 'run.py', repo / 'run.py')
    for sub in ('configs', 'scripts', 'evaluation', 'datasets'):
        shutil.copytree(ROOT / sub, repo / sub, ignore=shutil.ignore_patterns('__pycache__'))
    sources = '\n'.join(p.read_text() for p in (repo / 'scripts/custom_tasks').glob('*.sh'))
    # Simulate asset presence only. Never import a user environment, start a
    # server, or let these shell scripts see any native predictions.
    for relative in set(re.findall(r'(?:\.venvs|checkpoints|vendor)/[\w./+-]+', sources)):
        if '..' in Path(relative).parts:
            raise ValueError(relative)
        p = repo / relative
        if '/bin/' in relative:
            p.parent.mkdir(parents=True, exist_ok=True)
            continue
        if p.suffix in ('.json', '.pth', '.spm', '.py', '.yaml'):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        else:
            p.mkdir(parents=True, exist_ok=True)
    for rel in ('egm-8b/integrity_verified.json', 'groundingpi/integrity_verified.json'):
        p = repo / 'checkpoints' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    (repo / '.cache/moondream31/wheels').mkdir(parents=True)
    vg = repo.parent / 'dataset_and_pretrain_model/datasets/VG'
    for sub in ('ref_data_shuffled', 'image_data/rgbtvg/rgbtvg-images/all/rgb',
                'image_data/rgbtvg/rgbtvg-images/all/ir'):
        (vg / sub).mkdir(parents=True)
    conda = workspace / 'miniconda3'
    activation = conda / 'etc/profile.d/conda.sh'
    activation.parent.mkdir(parents=True)
    activation.write_text('conda() { export PATH="$CONDA_BASE/envs/$2/bin:$PATH"; }\n')
    # Qwen probes candidate interpreters before selecting one.
    probe = r'''if [ "${1:-}" = "-c" ] && [ "${2:-}" = "import encodings, torch, transformers" ]; then exit 0; fi
printf '%s\0' "$0" "$PWD" "$PROJECT_ROOT" "$ZENITH_HOME" "${PYTHONPATH:-}" "${PYTHONHOME:-}" "$@" > "$CHECK_FILE"
exit 83'''
    envs = [conda / 'envs' / name for name in ('GLIP', 'GroundingDINO', 'GroundingAnything', 'pytorch2.3.1')]
    envs.extend(d for d in (repo / '.venvs').iterdir() if (d / 'bin').is_dir())
    for env in envs:
        for name in ('python', 'python3.9', 'python3.10', 'python3.12'):
            candidate = env / 'bin' / name
            if runtime and not os.access(mapped(candidate, workspace), os.X_OK):
                continue
            executable(candidate, probe)
    return repo


def mapped(path, workspace):
    checkout = workspace / 'RGBTGrounding' / 'renamed-checkout'
    if path.is_relative_to(checkout):
        return ROOT / path.relative_to(checkout)
    return ROOT.parents[1] / path.relative_to(workspace)


def runtime_probe(workspace, selection):
    # Never evaluate the recorded shell command. Only pass its Python file
    # names to a fixed, CPU-only source compiler in the selected interpreter.
    def translate(text):
        checkout = workspace / 'RGBTGrounding' / 'renamed-checkout'
        return text.replace(str(checkout), str(ROOT)).replace(str(workspace), str(ROOT.parents[1]))
    binary = mapped(Path(selection['python']), workspace)
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='', PYTHONPATH=translate(selection['search']))
    env.pop('PYTHONHOME', None)
    if selection['pythonhome']:
        env['PYTHONHOME'] = translate(selection['pythonhome'])
    args = selection['args']
    files = [translate(a) for a in args if a.endswith('.py') and 'vendor/' not in a]
    code = ('import json,sys,pathlib,encodings,platform\n'
            'for f in sys.argv[1:]: compile(pathlib.Path(f).read_bytes(), f, "exec")\n'
            'print(json.dumps(dict(version=platform.python_version(),files=len(sys.argv)-1)))')
    options = ['-S'] if '-S' in args else []
    proc = subprocess.run([str(binary), *options, '-c', code, *files], cwd=ROOT, env=env,
                          text=True, capture_output=True, timeout=30)
    if proc.returncode or 'Error processing line' in proc.stderr:
        raise RuntimeError(proc.stderr[-600:] or f'Python exited with status {proc.returncode}')
    selection.update(json.loads(proc.stdout.splitlines()[-1]))


def check(workspace, registry, runtime=False):
    repo = fixture(workspace, runtime)
    home = workspace / 'unrelated-home'
    home.mkdir()
    env = dict(PATH=os.defpath, HOME=str(home), CUDA_VISIBLE_DEVICES='0',
               PYTHONDONTWRITEBYTECODE='1')
    stub = workspace / 'bin' / 'bash'
    executable(stub, 'printf "%s\\n" "$PWD" "$PROJECT_ROOT" "$ZENITH_HOME" "$@"')
    jobs = [(model, mode, cmd) for model, modes in registry.items() for mode, cmd in modes.items()]

    def test(job):
        model, mode, launcher = job
        command = [sys.executable, str(repo / 'run.py'), model, mode]
        options = ['--dry-run', '--output', 'path with spaces']
        result = subprocess.check_output([*command, '--', *options], cwd=workspace, text=True,
                                         env=dict(env, PATH=str(stub.parent)))
        lines = result.splitlines()
        expected = [*launcher, *options]
        if (shlex.split(lines[0]) != ['bash', *expected] or
                lines[1:] != [str(repo), str(repo), str(workspace), *expected]):
            raise RuntimeError(f'{model} {mode} failed dispatch: {lines!r}')
        marker = workspace / f'{model}-{mode}.bin'
        proc = subprocess.run(command, cwd=workspace, env=dict(env, CHECK_FILE=str(marker)),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=20)
        if proc.returncode != 83 or not marker.exists():
            return model, mode, dict(error=f'Exit {proc.returncode}: {proc.stdout[-500:]}')
        fields = marker.read_bytes().decode().split('\0')[:-1]
        python, cwd, project, base, search, pythonhome, *args = fields
        if (project, base, cwd) != (str(repo), str(workspace), str(repo)):
            return model, mode, dict(error=f'Unexpected project, workspace or cwd: {fields[:4]}')
        if not Path(python).is_relative_to(workspace):
            return model, mode, dict(error=f'Unexpected interpreter: {python}')
        for arg in args:
            if arg.endswith('.py') and 'vendor/' not in arg and not (repo / arg).is_file():
                return model, mode, dict(error=f'Missing Python entry: {arg}')
        selection = dict(python=python, args=args, search=search, pythonhome=pythonhome)
        if runtime:
            try:
                runtime_probe(workspace, selection)
            except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
                selection['error'] = str(exc)
        return model, mode, selection

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(test, jobs))
    errors = [(s, m, d['error']) for s, m, d in results if 'error' in d]
    for slug, mode, detail in errors:
        print(f'{slug} {mode}: {detail}', file=sys.stderr)
    scope = 'interpreter startup checks' if runtime else 'Bash checks with stand-in Python'
    print(f'{len(jobs)} dispatcher checks, {len(jobs)-len(errors)}/{len(jobs)} {scope} '
          f'in {workspace.name}', flush=True)
    return {(s, m): d for s, m, d in results}


def efficiency_help(model):
    # Opt in only from a prepared checkout. These are real native launchers.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for key in ('PYTHON', 'PYTHONPATH', 'PYTHONHOME', 'TASK_RUN_ID', 'TASK_OUTPUT'):
        env.pop(key, None)
    try:
        proc = subprocess.run([sys.executable, str(ROOT / 'run.py'), model, 'efficiency', '--', '--help'],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return model, 'Timed out waiting for native help'
    if proc.returncode or 'usage:' not in proc.stdout.lower():
        return model, f'Exit {proc.returncode}: {proc.stdout[-500:]}'
    return model, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, help='Write interpreter selections to JSON')
    parser.add_argument('--model', help='Limit checks to one model ID')
    parser.add_argument('--runtime', action='store_true',
                        help='Also start the selected local interpreters and compile direct entry scripts')
    parser.add_argument('--efficiency-help', action='store_true',
                        help='Invoke native efficiency help with GPUs hidden. Requires --runtime.')
    args = parser.parse_args()
    if args.efficiency_help and not args.runtime:
        parser.error('--efficiency-help requires --runtime in a prepared workspace')
    entries = json.loads((ROOT / 'configs/launchers.json').read_text())
    if args.model:
        if args.model not in entries:
            parser.error(f'Unknown model {args.model}')
        entries = {args.model: entries[args.model]}
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve() / 'home' / 'researcher'
        matrix = {}
        for layout in (base, base / 'mount-id'):
            paths = check(layout, entries)
            if any('error' in v for v in paths.values()):
                raise SystemExit(1)
            for (model, mode), selection in paths.items():
                path = str(Path(selection['python']).relative_to(layout)).replace('RGBTGrounding/renamed-checkout/', '<repo>/')
                if matrix.setdefault(model, {}).setdefault(mode, path) != path:
                    raise RuntimeError(f'Interpreter differs across layouts for {model} {mode}')
        failed = False
        if args.runtime:
            layout = base / 'local-runtime'
            paths = check(layout, entries, runtime=True)
            for (model, mode), info in paths.items():
                if 'error' in info:
                    failed = True
                    matrix[model][mode] = {'error': info['error'].replace(str(layout), '<workspace>')}
                else:
                    binary = str(Path(info['python']).relative_to(layout))
                    matrix[model][mode] = dict(python=binary.replace('RGBTGrounding/renamed-checkout/', '<repo>/'),
                                               version=info['version'], compiled=info['files'])
        if args.efficiency_help:
            passed = 0
            with ThreadPoolExecutor(max_workers=4) as pool:
                for slug, error in pool.map(efficiency_help, entries):
                    matrix[slug]['efficiency']['native_help'] = not error
                    if error:
                        print(f'{slug} efficiency help: {error}', file=sys.stderr)
                        failed = True
                    else:
                        passed += 1
            print(f'{passed}/{len(entries)} native efficiency help checks passed', flush=True)
        if args.matrix:
            args.matrix.write_text(json.dumps(matrix, indent=2) + '\n')
        if failed:
            raise SystemExit(1)
