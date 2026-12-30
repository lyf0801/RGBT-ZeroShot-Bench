"""Official Griffon REC prompt and parser; first returned box without GT selection."""
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/Griffon'))
from griffon.eval.run_griffon import extract

PATTERN=re.compile(r'(\[\d{1,}\.\d{3},\d{1,}\.\d{3},\d{1,}\.\d{3},\d{1,}\.\d{3}\])')


def build_prompt(expression):
    return f'Can you point out {expression} in the image and provide the coordinates of its location?'


def parse_response(response,width,height):
    try:
        candidates=extract(response,PATTERN)
        if not candidates:
            return dict(pred_xyxy=None,normalized_box=None,parse_error='No box accepted by official REC parser')
        box=candidates[0]['bbox']
        return dict(pred_xyxy=[v*s for v,s in zip(box,(width,height,width,height))],
                    normalized_box=box,parse_error=None)
    except (ValueError,IndexError,TypeError) as error:
        return dict(pred_xyxy=None,normalized_box=None,parse_error=str(error))
