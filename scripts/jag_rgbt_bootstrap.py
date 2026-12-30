"""Relocatable startup using unchanged original Jag packages."""
import runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
packages=ROOT/'.venvs/jag/lib/python3.12/site-packages'
if not packages.is_dir():raise FileNotFoundError(packages)
sys.path[:0]=[str(packages),str(ROOT/'vendor/Jag'),str(ROOT/'scripts'),str(ROOT)]
entry=Path(sys.argv[1]);entry=entry if entry.is_absolute() else ROOT/entry
sys.argv=[str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name='__main__')
