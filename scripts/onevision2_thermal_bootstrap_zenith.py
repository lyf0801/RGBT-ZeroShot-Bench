"""Read-only, relocated Python environment for official OV2 remote code."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
paths = [ROOT / '.venvs/glm46v_zenith/runtime',
         ROOT / '.venvs/regionreasoner_zenith/runtime',
         ROOT / '.venvs/egm/lib/python3.12/site-packages']
for path in paths:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *(str(p) for p in paths)]
mode, *args = sys.argv[1:]
if mode == 'env':
    import importlib.metadata
    from transformers import AutoConfig, AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from onevision2_integrity_zenith import SPECS
    checkpoint = ROOT / 'checkpoints' / SPECS['onevision2']['directory']
    config = AutoConfig.from_pretrained(str(checkpoint), trust_remote_code=True, local_files_only=True)
    cls = get_class_from_dynamic_module(config.auto_map['AutoModelForImageTextToText'], str(checkpoint), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True, local_files_only=True)
    print(cls.__name__, type(processor).__name__,
          {k: importlib.metadata.version(k) for k in ('torch', 'transformers', 'flash-attn')}, flush=True)
    print(processor.image_processor.to_dict(), flush=True)
elif mode == 'audit':
    script = ROOT / 'scripts/audit_onevision2_zenith.py'
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name='__main__')
elif mode == 'worker':
    script = ROOT / 'scripts/evaluate_onevision2_thermal_zenith.py'
    sys.argv = [str(script), '--model-key', 'onevision2', *args]
    runpy.run_path(str(script), run_name='__main__')
else:
    raise ValueError(f'Unknown entry mode: {mode}')
