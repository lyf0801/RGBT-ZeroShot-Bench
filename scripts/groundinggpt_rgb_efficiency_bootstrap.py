"""Same normal-startup dedicated venv and sys.path as accepted GroundingGPT RGB."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
entry = ROOT/'scripts/evaluate_groundinggpt_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
