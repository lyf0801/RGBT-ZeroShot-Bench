"""Official object-tag parsing and fixed single-box benchmark adaptation."""
import ast
from functools import lru_cache
from score_selected_region import select_region
from pathlib import Path
import re
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]


def build_prompt(expression):
    return f'Please detect {expression} in this image. Answer the question with object indexes.'


@lru_cache(1)
def official_parser():
    source = ROOT/'vendor/ChatRex/chatrex/tools/visualize.py'
    tree = ast.parse(source.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name == 'convert_all_cate_prediction_to_ans']
    ns = dict(re=re, Dict=Dict, List=List)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    return ns['convert_all_cate_prediction_to_ans']


def parse_response(response, candidate_boxes):
    answer = official_parser()(response)
    indices = []
    for tags in answer.values():
        for tag in tags:
            index = int(tag[4:-1])
            if 0 <= index < len(candidate_boxes) and index not in indices:
                indices.append(index)
    result = select_region(response, candidate_boxes)
    return dict(**result, selected_indices=indices,
                parse_error=None if result['pred_xyxy'] is not None else 'No valid first proposal')
