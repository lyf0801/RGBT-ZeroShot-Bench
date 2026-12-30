"""Load the RealVLG RGB-T dependencies from the current workspace."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.version_info[:2] != (3, 12):
    raise RuntimeError("Original RealVLG Python 3.12 is required")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from realvlgr1_rgbt_dependencies import package_views
packages = package_views(ROOT)
sys.path[2:2] = list(map(str, packages))
if sys.argv[1] == "--torchrun":
    sys.argv = ["torch.distributed.run", *sys.argv[2:]]
    runpy.run_module("torch.distributed.run", run_name="__main__")
else:
    entry = Path(sys.argv[1])
    entry = entry if entry.is_absolute() else ROOT / entry
    sys.argv = [str(entry), *sys.argv[2:]]
    runpy.run_path(str(entry), run_name="__main__")
