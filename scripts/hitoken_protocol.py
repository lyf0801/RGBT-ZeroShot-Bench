"""Hi-Token official model-card prompt and 1000-bin coordinate decoding."""
import re

TOKEN = re.compile(r'<([xy])_(hundreds|tens|ones)_([0-9])>')
ORDER = [(axis, scale) for axis in ('x', 'y', 'x', 'y')
         for scale in ('hundreds', 'tens', 'ones')]


def build_prompt(expression):
    return ('Please provide the bounding box coordinate of the region '
            f'this sentence describes: {expression}.')


def parse_response(response, width, height):
    matches = list(TOKEN.finditer(response))
    if len(matches) != 12:
        return dict(pred_xyxy=None, coordinate_indices=None,
                    parse_error=f'Expected 12 coordinate tokens, got {len(matches)}')
    if [(m[1], m[2]) for m in matches] != ORDER:
        return dict(pred_xyxy=None, coordinate_indices=None,
                    parse_error='Coordinate axis/place-value order differs from x_min,y_min,x_max,y_max')
    digits = [int(m[3]) for m in matches]
    indices = [100*digits[i]+10*digits[i+1]+digits[i+2] for i in (0, 3, 6, 9)]
    if indices[2] <= indices[0] or indices[3] <= indices[1]:
        return dict(pred_xyxy=None, coordinate_indices=indices, parse_error='Degenerate/reversed box')
    # Official model card: index / 999 is the normalized coordinate.
    box = [v/999*s for v, s in zip(indices, (width, height, width, height))]
    return dict(pred_xyxy=box, coordinate_indices=indices, parse_error=None)
