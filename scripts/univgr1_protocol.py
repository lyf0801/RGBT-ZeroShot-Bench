"""Prompt and box regex copied from official single-image LISA zero-shot evaluation.

Reference: vendor/UniVG-R1/eval/zero_shot/lisa_evaluation/eval.py.
No parser fallback, coordinate correction, answer reranking, or GT selection.
"""
import re

PATTERN = r'\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)'


def build_prompt(expression):
    return (f'Output the bounding box in the image corresponding to the instruction: {expression}. '
            'First output the thinking process in <think> </think> tags and then output '
            'the bounding box in <answer> </answer> tags.')


def parse_response(response, width, height):
    matches = re.findall(PATTERN, response)
    if not matches:
        return dict(pred_xyxy=None, coordinate_indices=None,
                    parse_error='No box matched official zero-shot coordinate-pair regex')
    box = list(map(int, matches[0]))
    return dict(pred_xyxy=[v/1000*s for v, s in zip(box, (width,height,width,height))],
                coordinate_indices=box, parse_error=None)
