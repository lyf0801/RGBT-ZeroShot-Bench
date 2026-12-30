"""Pinned InternVL family: preserve the CURRENT single-modal inference contracts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    'internvl2': dict(checkpoint='internvl2-8b', repo='OpenGVLab/InternVL2-8B',
        revision='6fb9ad6924f69424e57fab2ab061d707688f0296', flash=True, transformers='4.44.2', template='internlm2-chat'),
    'internvl25': dict(checkpoint='internvl2_5-8b', repo='OpenGVLab/InternVL2_5-8B',
        revision='e9e4c0dc1db56bfab10458671519b7fa3dd29463', flash=False, transformers='4.44.2', template='internvl2_5'),
    'internvl3': dict(checkpoint='internvl3-8b', repo='OpenGVLab/InternVL3-8B',
        revision='853e3a797a661694b1b8ece0cb72dc2b23e3dac9', flash=False, transformers='4.57.1', template='internvl2_5'),
    'internvl35': dict(checkpoint='internvl3_5-8b', repo='OpenGVLab/InternVL3_5-8B',
        revision='9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79', flash=False, transformers='4.57.1', template='internvl2_5'),
}
GENERATION = dict(do_sample=False, num_beams=1, max_new_tokens=100, min_new_tokens=1)
TASK = 'Please provide the bounding box coordinate of the region this sentence describes: <ref>{expression}</ref>'

def build_prompt(expression):
    phrase = ' '.join(str(expression).split())
    if not phrase:
        raise ValueError('Empty native referring expression')
    return phrase, TASK.format(expression=phrase)

def dependencies(key):
    import importlib.metadata as metadata
    import transformers
    if transformers.__version__ != SPECS[key]['transformers']:
        raise RuntimeError(f'{key}: expected current native transformers {SPECS[key]["transformers"]}, got {transformers.__version__}; use its existing single-modal environment')
    if key in ('internvl2', 'internvl25'):
        import sentencepiece
        if metadata.version('tokenizers') != '0.19.1' or sentencepiece.__version__ != '0.2.0':
            raise RuntimeError('InternLM2 requires the verified existing tokenizers0.19.1/sentencepiece0.2.0 environment')
    if SPECS[key]['flash']:
        import flash_attn
        if flash_attn.__version__ != '2.8.3':
            raise RuntimeError('InternVL2 must retain the installed FlashAttention2 2.8.3 backend')
