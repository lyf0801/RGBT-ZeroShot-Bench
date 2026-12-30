"""CPU-only, explicitly versioned REC output corrections; no model or GT selection."""
import ast
from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
FIRST_SELECTED_POLICY = (
    'Benchmark selection rule: first literal <objN> tag '
    'inside complete case-sensitive <objects>...</objects> regions in raw response '
    'text order, including repeated ground labels; region content may span lines. '
    'Ignore object mentions outside these regions. Missing tag, out-of-range '
    'first index or invalid first proposal geometry is invalid; never skip to a '
    'later index. No union, score sorting, GT selection or candidate-zero fallback.'
)


@lru_cache(2)
def official_object_parser(method):
    relative = {'chatrex': 'vendor/ChatRex/chatrex/tools/visualize.py',
                'rexseek': 'vendor/RexSeek/rexseek/tools/visualize.py'}[method]
    source = ROOT / relative
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == 'convert_all_cate_prediction_to_ans']
    if len(nodes) != 1:
        raise RuntimeError('Expected exactly one released object parser')
    namespace = dict(re=re, Dict=Dict, List=List)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['convert_all_cate_prediction_to_ans']


def selected_indices(method, response, count):
    indices = []
    for tags in official_object_parser(method)(response).values():
        for tag in tags:
            index = int(tag[4:-1])
            if 0 <= index < count and index not in indices:
                indices.append(index)
    return indices


def raw_selected_indices(response):
    """Literal chosen-object order, independent of author dict/filter behavior.

    Keep duplicate and out-of-range tags for provenance. Only complete formal
    objects regions count; prose/reasoning references outside do not select.
    """
    return [int(token) for region in re.findall(r'<objects>(.*?)</objects>', response, re.S)
            for token in re.findall(r'<obj(\d+)>', region)]


def valid_geometry(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) for value in box)
            and box[2] > box[0] and box[3] > box[1])


def first_selected_box(indices, candidates):
    if not indices or not 0 <= indices[0] < len(candidates):
        return None
    box = candidates[indices[0]]
    return list(box) if valid_geometry(box) else None


def viscot_author_box(response, width, height):
    """Match released REC/calculation.py whole-string conversion, without clip.

    The author does not search for an arbitrary coordinate tuple in prose. The
    first four comma-space-separated values of the complete stripped response
    must convert to floats after the author's literal replace operations.
    """
    pieces = response.replace(' .', '').replace('[', '').replace(']', '').split(', ')
    try:
        padded = [float(pieces[index]) * max(width, height) for index in range(4)]
    except (ValueError, IndexError, TypeError, OverflowError):
        return None, None
    if not valid_geometry(padded):
        return None, None
    dx = (height - width) // 2 if height > width else 0
    dy = (width - height) // 2 if width > height else 0
    original = [padded[0] - dx, padded[1] - dy,
                padded[2] - dx, padded[3] - dy]
    return original, padded


def viscot_padded_gt(gt, width, height):
    dx = (height - width) // 2 if height > width else 0
    dy = (width - height) // 2 if width > height else 0
    return [gt[0] + dx, gt[1] + dy, gt[2] + dx, gt[3] + dy]
