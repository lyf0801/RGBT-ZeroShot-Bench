#!/usr/bin/env python3
"""Use existing APE/Detectron2/Torch2.3.1 dependencies without modifying them."""
import os
from pathlib import Path
import runpy
import sys
root=Path(os.environ['PROJECT_ROOT']).resolve()
base=Path(os.environ['APE_PYTHON_BASE'])
paths=[root/'scripts',root/'vendor/APE',root/'vendor/detrex',
       root/'.venvs/visionllmv2/lib/python3.10/site-packages',base/'lib/python3.10/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(f'Missing original APE dependency: {path}')
sys.path[:0]=[str(path) for path in paths]
# The detrex config link can become stale after relocation. Redirect only
# this process's resource requests to the identical vendored config files.
import pkg_resources
original_resource_filename = pkg_resources.resource_filename

def thermal_resource_filename(package, resource):
    if package == 'detrex.config' and resource.startswith('configs/'):
        local = root/'vendor/detrex'/resource
        if local.is_file():
            return str(local)
    return original_resource_filename(package, resource)

pkg_resources.resource_filename = thermal_resource_filename
script=root/'scripts/evaluate_ape_thermal.py'
sys.argv=[str(script)]+sys.argv[1:]
runpy.run_path(str(script),run_name='__main__')
