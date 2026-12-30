"""TreeVGR project REC: author system, common task, first FINAL box."""
import json
import math
import re

TASK_TEMPLATE = 'Locate the object that matches the description "{ref_sentence}" in the image. Report bbox coordinates in JSON format.'
SYSTEM_PROMPT = 'A conversation between user and assistant. The user asks a question, and the Assistant solves it. The assistant MUST first think about the reasoning process in the mind and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively. When referring to particular objects in the reasoning process, the assistant MUST localize the object with bounding box coordinates between <box> and </box>. You MUST strictly follow the format.'
GENERATION = dict(top_p=0.001, top_k=1, temperature=0.01, repetition_penalty=1.0, max_new_tokens=1024, use_cache=True, do_sample=True)
PROCESSOR = dict(min_pixels=1280*28*28, max_pixels=16384*28*28)
COORDINATES = 'absolute xyxy in PROCESSOR image pixels, inverse-map x*original_width/processed_width and y*original_height/processed_height; current checkpoint/project-task reference supported by GT-free controlled-resolution probe on 2026-11-14; NOT an author-published independent REC contract'
SELECTION = 'first box in FINAL answer, in response order; ignore reasoning boxes; invalid first box is a miss, never fall through; no union, GT selection, or clipping'
AUTHOR_REVISION = '80cb62d95678ecf14df17b8557046dd6e97ca959'

def task_prompt(expression):
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError('A nonempty verbatim referring expression is required')
    return TASK_TEMPLATE.format(ref_sentence=expression)

def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: '+key)
        result[key] = value
    return result

def _reject_constant(value):
    raise ValueError('Nonfinite JSON constant: '+value)

def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Nonfinite JSON number: '+value)
    return number

def _coordinate_fields(data):
    if isinstance(data, dict):
        present = [data[key] for key in ('bbox_2d', 'bbox', 'box', 'box_2d') if key in data]
        if not present:
            if 'boxes' in data:
                return _coordinate_fields(data['boxes'])
            return [None]
        if any(value != present[0] for value in present[1:]):
            return [None]
        return _coordinate_fields(present[0])
    if isinstance(data, list):
        if not data:
            return [None]
        if len(data) == 4 and not any(isinstance(x, (dict, list)) for x in data):
            return [data]
        return [field for entry in data for field in _coordinate_fields(entry)]
    return [None]

def parse_first_final_box(response, width, height, processed_width=None, processed_height=None):
    """No GT input. First candidate is retained even when later boxes are valid."""
    result = dict(pred_xyxy=None, raw_coordinate_fields=[], selected_box_index=None,
                  selection_policy=SELECTION, parse_error=None)
    def fail(reason):
        result['parse_error'] = reason
        return result
    if not isinstance(response, str):
        return fail('non_text_response')
    # Generation begins after an official prefilled <think>. Its closing tag is
    # therefore needed even though the opening tag is normally outside response.
    end_think = response.find('</think>')
    if end_think < 0:
        return fail('unfinished_or_missing_reasoning_close')
    if response.count('</think>') != 1 or response.count('<think>') > 1:
        return fail('reopened_or_multiple_reasoning_regions')
    final = response[end_think+len('</think>'):].strip()
    if '<think>' in final or '<tool_call>' in final:
        return fail('unfinished_reasoning_or_tool_call')
    if '<answer>' in final or '</answer>' in final:
        matches = list(re.finditer(r'<answer>(.*?)</answer>', final, re.S))
        if len(matches) != 1 or final.count('<answer>') != 1 or final.count('</answer>') != 1:
            return fail('missing_or_multiple_final_answer_regions')
        outside = final[:matches[0].start()] + final[matches[0].end():]
        outside = re.sub(r'<\|[^>]*\|>', '', outside).strip()
        if outside:
            return fail('ambiguous_text_outside_final_answer')
        final = matches[0].group(1).strip()
    else:
        # The benchmark prompt requests JSON. A completed reasoning block followed by
        # JSON without answer tags remains parseable, with format recorded.
        final = re.sub(r'<\|[^>]*\|>', '', final).strip()
    native = re.findall(r'<box>(.*?)</box>', final, re.S)
    if native:
        if re.sub(r'<box>.*?</box>', '', final, flags=re.S).strip():
            return fail('ambiguous_mixed_final_formats')
        fields = []
        for block in native:
            try:
                fields.extend(_coordinate_fields(json.loads(block, object_pairs_hook=_pairs, parse_constant=_reject_constant, parse_float=_finite_float)))
            except (ValueError, TypeError):
                fields.append(None)
        result['output_format'] = 'native_box_tags'
    else:
        fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', final, re.S)
        if fence:
            final = fence.group(1)
        try:
            data = json.loads(final, object_pairs_hook=_pairs, parse_constant=_reject_constant, parse_float=_finite_float)
        except (ValueError, TypeError):
            return fail('malformed_or_duplicate_key_final_json')
        fields = _coordinate_fields(data)
        result['output_format'] = 'json'
    result['raw_coordinate_fields'] = fields
    if not fields:
        return fail('missing_final_box')
    result['selected_box_index'] = 0
    first = fields[0]
    if not (isinstance(first, list) and len(first) == 4 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in first)):
        return fail('invalid_first_final_box')
    x1, y1, x2, y2 = first
    iw = width if processed_width is None else processed_width
    ih = height if processed_height is None else processed_height
    if iw <= 0 or ih <= 0 or width <= 0 or height <= 0:
        return fail('invalid_image_dimensions')
    if not (0 <= x1 < x2 <= iw and 0 <= y1 < y2 <= ih):
        return fail('first_final_box_outside_processor_image_or_degenerate')
    result['pred_xyxy'] = [x1*width/iw, y1*height/ih, x2*width/iw, y2*height/ih]
    return result
