"""Read-only original GLM non-thinking package environment, T-only worker."""
import os
import runpy
import sys
from pathlib import Path

root = Path(os.environ['PROJECT_ROOT']).resolve()
paths = [root, root/'scripts', root/'.venvs/glm46v_zenith/runtime',
         root/'.venvs/karl/lib/python3.12/site-packages',
         root/'.venvs/egm/lib/python3.12/site-packages',
         root/'.venvs/jag/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original GLM dependency: {path}')
sys.path[:0] = [str(path) for path in paths]
script = root/'scripts/evaluate_glm46v_nothinking_thermal.py'
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
