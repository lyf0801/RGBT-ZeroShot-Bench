"""Read-only current corrected LLMDet dependencies on either project mount."""
import os,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if sys.version_info[:2]!=(3,12):raise RuntimeError('Original GroundingAnything Python3.12 required')
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'.venvs/llmdet_rec_packages'),str(ROOT/'.venvs/egm/lib/python3.12/site-packages')]
os.environ.setdefault('NLTK_DATA',str(ROOT/'.cache/llmdet_rec/nltk_data'))
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name='__main__')
