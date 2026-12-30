"""Reuse the unchanged native Gemma environment bootstrap, then RGB-T evaluator."""
from pathlib import Path
import runpy
import sys
root=Path(__file__).resolve().parents[1]
runpy.run_path(str(root/'scripts/gemma4_bootstrap_zenith.py'),run_name='gemma4_rgbt_environment')
script=root/'scripts/evaluate_gemma4_e4b_rgbt_zenith.py'
sys.argv=[str(script),*sys.argv[1:]]
runpy.run_path(str(script),run_name='__main__')
