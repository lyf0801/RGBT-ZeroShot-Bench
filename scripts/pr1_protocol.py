"""Exact official PR1 parser functions and original-image coordinate mapping."""
import re

def parse_float_sequence_within(input_str):
    """Extract the first sequence of four floating-point numbers from the string"""
    patterns = [
        r"\[\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*)\s*\]",  # [x1,y1,x2,y2]
        r"\(\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*)\s*\)",  # (x1,y1,x2,y2)
        r"\(\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)\s*,\s*\(\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*)\s*\)"  # (x1,y1),(x2,y2)
    ]
    
    for pattern in patterns:
        match = re.search(pattern, input_str)
        if match:
            return [float(match.group(i)) for i in range(1, 5)]
    return [0.0, 0.0, 0.0, 0.0]

def extract_bbox_answer(content):
    """Extract bounding box from model output"""
    is_qwen2vl = "<|box_start|>" in content
    bbox = parse_float_sequence_within(content)
    return (bbox if is_qwen2vl else [int(x*1000) for x in bbox]), is_qwen2vl

def build_prompt(expression):
    return f'Output the bounding box of the {expression} in the image.'


def parse_response(response,width,height):
    box,normalized=extract_bbox_answer(response)
    valid=box[2]>box[0] and box[3]>box[1]
    pred=[v/1000*s for v,s in zip(box,(width,height,width,height))] if normalized else [v/1000 for v in box]
    return dict(pred_xyxy=pred if valid else None,coordinate_indices=box,
                normalized_1000=normalized,parse_error=None if valid else 'Missing or degenerate official parsed box')
