"""Prompts and box decoders shared by the single-image and paired evaluators."""
import json
import math
import re

TASK_TEMPLATE = 'Locate the object that matches the description "{ref_sentence}" in the image. Report bbox coordinates in JSON format.'
SPECS = {
 'deepeyes': dict(directory='deepeyes-7b', repo='ChenShawn/DeepEyes-7B', revision='3b31e4b342592d14cb12bb8434a6ea55e9cd78c8', coordinates='xyxy processed-image pixels; benchmark adaptation of the Qwen2.5-VL framework; not DeepEyes-published REC contract', generation=dict(max_new_tokens=1024,do_sample=False,num_beams=1,use_cache=True)),
 'groundinggpt': dict(directory='groundinggpt-7b',repo='zwli/GroundingGPT',revision='810b9290775b7fb84165efd88f681393c7a9596b',coordinates='native postprocess_output: normalized square xyxy -> round pixels -> remove integer padding -> normalized 3 decimals/clip -> original pixels',generation=dict(do_sample=True,temperature=.2,max_new_tokens=512,use_cache=True)),
 'keye15': dict(directory='keye-vl-1_5-8b',repo='Kwai-Keye/Keye-VL-1_5-8B',revision='b4d413e4f42a3999af1f5ba0e281c7d51d6b93de',coordinates='Official Keye1.5 technical report2509.01563v3 section3.1.3/Table1: integer xyxy normalized [0,1000), mapped using original image width/height; author REC task not published',generation=dict(max_new_tokens=1024,checkpoint_sampling=True,mode_token='/no_think')),
}
MINICPM_AUTHOR_TASK = 'Please provide the bounding box coordinate of the region this sentence describes: <ref>{ref_sentence}</ref>'
# GroundingGPT paper v5, Image Grounding (4.2.1), explicitly describes its
# RefCOCO/+/g REC task as "Output the coordinate of <exp>". The expression
# placeholder is replaced verbatim; this must not use the project JSON task.
GROUNDINGGPT_AUTHOR_TASK = 'Output the coordinate of {ref_sentence}'
AUTHOR_TASK_TEMPLATES = {'minicpm45': MINICPM_AUTHOR_TASK,
                         'groundinggpt': GROUNDINGGPT_AUTHOR_TASK}
VECTOR = re.compile(r'\[\s*([^\[\]]+)\s*\]')

def task_prompt(expression, model_key=None):
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError('Nonempty original referring expression required')
    return AUTHOR_TASK_TEMPLATES.get(model_key, TASK_TEMPLATE).format(ref_sentence=expression)

def one_box(fields, boxes, error=None):
    valid = len(boxes) == 1 and boxes[0] is not None
    return dict(pred_xyxy=boxes[0] if valid else None, raw_coordinate_fields=fields,
                candidate_boxes=boxes, parse_error=None if valid else error or ('multiple_final_boxes' if len(boxes)>1 else 'missing_or_invalid_final_box'))

def numbers(values):
    return (isinstance(values,(list,tuple)) and len(values)==4 and
            all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in values))

def map_xyxy(values,w,h,iw,ih):
    if not numbers(values) or iw<=0 or ih<=0:return None
    x1,y1,x2,y2=values
    if not (0<=x1<x2<=iw and 0<=y1<y2<=ih):return None
    return [x1*w/iw,y1*h/ih,x2*w/iw,y2*h/ih]

def json_boxes(response,w,h,iw,ih,key='bbox_2d',yxyx=False):
    text=response.strip()
    if '<tool_call>' in text:return one_box([],[], 'tool_call_in_direct_rec_response')
    fence=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S)
    if fence:text=fence.group(1)
    try:data=json.loads(text)
    except (ValueError,TypeError):return one_box([],[],'missing_or_malformed_json')
    entries=[data] if isinstance(data,dict) else data if isinstance(data,list) else []
    aliases=('bbox_2d','bbox') if key=='bbox_2d' else (key,)
    fields=[]
    for item in entries:
        if not isinstance(item,dict):fields.append(None);continue
        present=[item[k] for k in aliases if k in item]
        # Two conflicting coordinate fields are not one unambiguous box.
        fields.append(present[0] if len(present)==1 or len(present)>1 and all(v==present[0] for v in present) else None)
    boxes=[]
    for v in fields:
        values=[v[1],v[0],v[3],v[2]] if yxyx and numbers(v) else v
        boxes.append(map_xyxy(values,w,h,iw,ih))
    return one_box(fields,boxes)

def vectors(text):
    fields=[]
    for match in VECTOR.finditer(text):
        try:v=[float(x.strip()) for x in match.group(1).split(',')]
        except ValueError:v=None
        fields.append(v if numbers(v) else None)
    return fields

def keye_boxes(response,w,h):
    # Every native final block is included, so multiple blocks cannot hide behind
    # a first-match regex. Never take a box from unfinished thinking/tool output.
    final=response.rsplit('</think>',1)[-1]
    if '<think>' in final or '<tool_call>' in final:return one_box([],[],'unfinished_reasoning_or_tool_call')
    native=re.findall(r'<\|box_start\|>(.*?)<\|box_end\|>',final,re.S)
    fields=[v for part in native for v in vectors(part)] if native else vectors(final)
    boxes=[map_xyxy(v,w,h,1000,1000) if numbers(v) and all(0<=x<1000 and float(x).is_integer() for x in v) else None for v in fields]
    return one_box(fields,boxes)

def minicpm_boxes(response,w,h):
    parts=re.findall(r'<box>(.*?)</box>',response,re.S)
    if not parts:return json_boxes(response,w,h,1000,1000)
    fields=[]
    for part in parts:
        try:v=[int(x) for x in part.strip().split()]
        except ValueError:v=None
        fields.append(v if numbers(v) else None)
    return one_box(fields,[map_xyxy(v,w,h,1000,1000) for v in fields])

def groundinggpt_boxes(postprocessed,w,h):
    # Called only AFTER the exact author postprocess_output function. No alternate
    # units or continuous padding inversion may replace its rounding chain.
    fields=vectors(postprocessed)
    return one_box(fields,[map_xyxy(v,w,h,1,1) for v in fields])
