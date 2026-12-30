"""Run efficiency with the same dependencies as the GLM RGB evaluator."""
import runpy
import sys

from nonthinking_single_bootstrap import configure_dependencies

root = configure_dependencies('glm46v')
entry = root / 'scripts/evaluate_glm46v_nothinking_rgb_efficiency.py'
sys.argv = [str(entry), *sys.argv[1:]]
runpy.run_path(str(entry), run_name='__main__')
