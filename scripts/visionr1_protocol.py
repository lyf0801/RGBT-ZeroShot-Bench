"""Official Vision-R1 Qwen2.5-VL REC prompt and parser."""
import ast
import math
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'vendor/Griffon/Vision-R1/eval/eval_localization.py'


@lru_cache(1)
def official():
    tree = ast.parse(SOURCE.read_text())
    wanted = {'VOCAB_IMAGE_W', 'VOCAB_IMAGE_H'}
    nodes = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id in wanted for t in n.targets)]
    nodes += [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name in {'parse_rec_output', 'parse_json'}]
    namespace = {'re': re}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 str(SOURCE), 'exec'), namespace)
    return namespace


def build_prompt(expression):
    return ('Please provide the bounding box coordinate of the region this sentence describes: '
            f'<ref>{expression}</ref>')


def parse_response(text, width, height, input_width, input_height):
    """Map Qwen2.5-VL pixel boxes using the actual model input grid.

    See official inference.py: plot_bounding_boxes(..., input_width,
    input_height). The unrelated eval_localization VOCAB_IMAGE constants
    must not be used as the coordinate system of this checkpoint's output.
    """
    if input_width <= 0 or input_height <= 0:
        raise ValueError('Actual model input dimensions are required')
    namespace = official()
    parsed = namespace['parse_json'](text)
    box = None
    pattern = 'official-rec-regex'
    try:
        output = ast.literal_eval(parsed)
        if isinstance(output, dict):
            output = [output]
        for item in output:
            candidate = item.get('bbox_2d') if isinstance(item, dict) else None
            if candidate is not None and len(candidate) == 4:
                box = [float(v) for v in candidate]
                pattern = 'official-json'
                break
    except Exception:
        pass
    if box is None:
        box = namespace['parse_rec_output']('<ref>object</ref>', text)[0]['bbox_2d']
    # JSON round-trips tuples as lists; use one stable type for resumed rows.
    box = [float(v) for v in box]
    valid = all(math.isfinite(v) for v in box) and box[2] > box[0] and box[3] > box[1]
    pred = [box[0] * width / input_width, box[1] * height / input_height,
            box[2] * width / input_width, box[3] * height / input_height] if valid else None
    return dict(pred_xyxy=pred, coordinate_indices=box, parser_pattern=pattern,
                parse_error=None if valid else 'No valid box from official parser')
