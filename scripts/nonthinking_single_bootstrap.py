#!/usr/bin/env python3
"""Use the same dependency order for single-GPU REC and efficiency."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import runpy
import sys


def configure_dependencies(method):
    root = Path(os.environ['PROJECT_ROOT']).resolve()
    if method == 'mimovl':
        paths = [root/'vendor/MiMoVL_zenith', root/'.venvs/mimovl_zenith/runtime',
                 root/'.venvs/karl/lib/python3.12/site-packages', root/'.venvs/egm/lib/python3.12/site-packages']
    elif method == 'glm46v':
        paths = [root/'.venvs/glm46v_zenith/runtime', root/'.venvs/karl/lib/python3.12/site-packages',
                 root/'.venvs/egm/lib/python3.12/site-packages', root/'.venvs/jag/lib/python3.12/site-packages']
    else:
        raise ValueError(method)
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(f'Missing existing runtime dependency: {path}')
    sys.path[:0] = [str(root/'scripts')] + [str(path) for path in paths]
    return root


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--method', choices=('mimovl', 'glm46v'), required=True)
    args, remaining = parser.parse_known_args()
    root = configure_dependencies(args.method)
    from groundbench_paths import rgb_image_root

    with ExitStack() as stack:
        if '--data-root' in remaining:
            index = remaining.index('--data-root') + 1
            remaining[index] = str(stack.enter_context(rgb_image_root(remaining[index])))
        script = root/f'scripts/evaluate_{args.method}_nothinking.py'
        sys.argv = [str(script)] + remaining
        runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
