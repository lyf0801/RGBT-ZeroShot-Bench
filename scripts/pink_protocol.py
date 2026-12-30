"""Official Pink REC prompt and output-coordinate protocol, without GT inputs."""
import ast
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'vendor/Pink-official'


def build_prompts(expressions, seed=0):
    # Read the actual official template lists, avoiding training dataset imports.
    tree = ast.parse((SOURCE/'pink/datasets/Templates.py').read_text())
    templates = {node.targets[0].id: ast.literal_eval(node.value)
                 for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in ('VisualGrounding', 'GroundingCaption')}
    sys.path.insert(0, str(SOURCE))
    from pink.conversation import conv_templates
    rng = random.Random(seed)
    prompts = []
    for expression in expressions:
        question = rng.choice(templates['VisualGrounding']).replace(' <image>', '')
        question = question.replace('<expr>', '<des>'+expression+'</des>')
        conv = conv_templates['llamav2'].copy()
        conv.messages = []
        conv.set_system('Image: '+'<im_patch>'*256)
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompts.append(conv.get_prompt())
        # Official collator also draws an unused grounding-caption prompt.
        # Preserve its RNG consumption, without constructing any GT prompt.
        rng.choice(templates['GroundingCaption'])
    return prompts


def parse_response(response, width, height):
    # Matches exactly the official eval_vg.py pattern and exactly-four rule.
    values = re.findall(r'[0-9]\.[0-9][0-9][0-9]', response)
    normalized = list(map(float, values)) if len(values) == 4 else None
    pred = None
    if normalized is not None:
        candidate = [v*s for v,s in zip(normalized, (width,height,width,height))]
        if all(math.isfinite(v) for v in candidate) and candidate[2] > candidate[0] and candidate[3] > candidate[1]:
            pred = candidate
    return dict(pred_xyxy=pred, normalized_box=normalized)
