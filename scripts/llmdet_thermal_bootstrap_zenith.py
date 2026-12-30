"""Read-only package bootstrap for both original and relocated project roots."""
import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/'scripts'), str(root/'.venvs/llmdet_rec_packages'),
                str(root/'.venvs/egm/lib/python3.12/site-packages')]
os.environ.setdefault('NLTK_DATA', str(root/'.cache/llmdet_rec/nltk_data'))
mode, *args = sys.argv[1:]
entries = {'worker': 'evaluate_llmdet_thermal_zenith.py', 'test': 'test_llmdet_rec.py',
           'verify': 'verify_llmdet.py'}
if mode not in entries:
    raise ValueError(mode)
entry = root/'scripts'/entries[mode]
sys.argv = [str(entry), *args]
runpy.run_path(str(entry), run_name='__main__')
