"""Enter the unchanged, relocated Griffon dependency closure read-only."""
import os, runpy, sys
from pathlib import Path
root = Path(os.environ['PROJECT_ROOT']).resolve()
paths = [root/'scripts', root, root/'vendor/Griffon',
         root/'.venvs/griffong/lib/python3.12/site-packages',
         root/'.venvs/griffong_t_zenith/runtime']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing current Griffon dependency: {path}')
sys.path[:0] = [str(p) for p in paths]
if __name__ == '__main__':
    script = root/'scripts/evaluate_griffong_rgbt_zenith.py'
    sys.argv = [str(script), *sys.argv[1:]]
    runpy.run_path(str(script), run_name='__main__')
