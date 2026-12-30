"""Load project annotations without shadowing SAT's Hugging Face datasets."""
import importlib
import sys
import types
from pathlib import Path

name = '_cogcom_project_datasets'
if name not in sys.modules:
    package = types.ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'datasets')]
    sys.modules[name] = package
split_path = importlib.import_module(name + '.rgbt_grounding').split_path
