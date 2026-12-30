"""Run the exact retained Gemma RGB dependency bootstrap before efficiency."""
from pathlib import Path
import runpy
import sys

root=Path(__file__).resolve().parents[1]
runpy.run_path(str(root/'scripts/gemma4_bootstrap_zenith.py'),run_name='original_gemma_rgb_dependency_view')
entry=root/'scripts/evaluate_gemma4_e4b_rgb_efficiency.py'
sys.argv=[str(entry),*sys.argv[1:]]
runpy.run_path(str(entry),run_name='__main__')
