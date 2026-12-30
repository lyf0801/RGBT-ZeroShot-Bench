"""Isolated Gemma 4 runtime; no installation into existing model environments."""
import importlib.metadata
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = [ROOT / '.venvs/gemma4_zenith/runtime',
         ROOT / '.venvs/glm46v_zenith/runtime',
         ROOT / '.venvs/regionreasoner_zenith/runtime',
         ROOT / '.venvs/egm/lib/python3.12/site-packages']
for path in PATHS:
    if not path.is_dir():
        raise FileNotFoundError(path)
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), *(str(p) for p in PATHS)]


def main():
    key, mode, *args = sys.argv[1:]
    from gemma4_integrity_zenith import SPECS
    if key not in SPECS:
        raise ValueError(key)
    if mode == 'env':
        from transformers import AutoConfig, AutoProcessor, AutoModelForMultimodalLM
        checkpoint = ROOT / 'checkpoints' / SPECS[key]['directory']
        if not (checkpoint / 'tokenizer.json').is_file():
            raise FileNotFoundError('Official tokenizer.json not downloaded yet; refuse an empty fallback tokenizer')
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        print(config.architectures, type(processor).__name__, flush=True)
        print({k: importlib.metadata.version(k) for k in
               ('torch', 'torchvision', 'transformers', 'tokenizers', 'huggingface-hub')}, flush=True)
        print(processor.image_processor.to_dict(), flush=True)
        print('Registered model:', AutoModelForMultimodalLM._model_mapping[type(config)].__name__, flush=True)
    else:
        scripts = {'worker': 'evaluate_gemma4_zenith.py',
                   'parallel': 'run_gemma4_parallel_zenith.py',
                   'audit': 'audit_gemma4_zenith.py'}
        script = ROOT / 'scripts' / scripts[mode]
        sys.argv = [str(script), '--model-key', key, *args]
        runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
