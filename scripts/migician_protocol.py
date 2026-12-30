"""Load the official Migician grounding protocol without other model dependencies."""
import ast
import copy
from functools import lru_cache
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'vendor/Migician/eval'


@lru_cache(maxsize=1)
def official_functions():
    utils = ast.parse((SOURCE/'utils.py').read_text())
    evaluation = ast.parse((SOURCE/'MIG_bench_eval.py').read_text())
    nodes = [n for n in utils.body if isinstance(n, ast.FunctionDef) and n.name == 'extract_bbox']
    nodes += [n for n in evaluation.body if isinstance(n, ast.FunctionDef) and n.name == 'qwen2_process']
    nodes += [n for n in evaluation.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'PROMPT_TEMPLATE' for t in n.targets)]
    fn = next(n for n in evaluation.body if isinstance(n, ast.FunctionDef) and n.name == 'migician_eval')
    loop = next(n for n in fn.body if isinstance(n, ast.For))
    correction = next(n for n in loop.body if isinstance(n, ast.Try))
    scale = ast.FunctionDef(name='official_y_scale',
        args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='prediction')],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[correction, ast.Return(value=ast.Name(id='prediction',ctx=ast.Load()))],decorator_list=[])
    nodes.append(scale)
    namespace = {'re': re}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
                 str(SOURCE/'MIG_bench_eval.py'), 'exec'), namespace)
    return namespace


def build_question(expression):
    # Official README's referring-grounding instruction, adapted to one image.
    return ('Give the bounding box of the region this sentence refers to: '
            f'<|object_ref_start|>{expression}<|object_ref_end|>.')


def build_messages(image, expression):
    return official_functions()['qwen2_process'](
        dict(images=[str(image)], question=build_question(expression)))


def build_prompt(expression):
    return build_messages('RGB_IMAGE', expression)[0]['content'][-1]['text']


def parse_response(response, width, height):
    funcs = official_functions()
    raw = funcs['extract_bbox'](response)
    corrected = funcs['official_y_scale'](copy.deepcopy(raw))
    # Official calculate_iou uses the first box when extract_bbox returns several.
    selected = corrected[0] if corrected and isinstance(corrected[0], list) else corrected
    valid = (len(selected) == 4 and all(isinstance(x, (int,float)) and math.isfinite(x) for x in selected)
             and selected[2] > selected[0] and selected[3] > selected[1])
    return dict(pred_xyxy=[v*s for v,s in zip(selected,(width,height,width,height))] if valid else None,
                normalized_box=selected if selected else None,
                raw_normalized_boxes=raw, official_normalized_boxes=corrected,
                parse_error=None if valid else 'No valid box after official extraction/scaling')
