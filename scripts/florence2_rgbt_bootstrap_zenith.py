"""Use the unchanged relocated Florence-2 Thermal interpreter and native dependencies."""
from pathlib import Path
import runpy
import sys
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'scripts'),str(root)]
runpy.run_path(str(root/'scripts/evaluate_florence2_rgbt_zenith.py'),run_name='__main__')
