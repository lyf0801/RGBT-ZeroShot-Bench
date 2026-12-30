"""Resolve the native environment before importing the model evaluator."""
import runpy
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    model, *args = sys.argv[1:]
    if model not in ('deepeyes', 'keye15', 'groundinggpt'):
        raise SystemExit('Unknown model: ' + model)
    paths = [root, root / 'scripts']
    if model in ('deepeyes', 'keye15'):
        paths += [root / f'.venvs/{model}_zenith/runtime',
                  root / '.venvs/regionreasoner_zenith/runtime',
                  root / '.venvs/egm/lib/python3.12/site-packages']
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(path)
    sys.path[:0] = [str(p) for p in paths]
    script = root / 'scripts' / f'evaluate_{model}.py'
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
