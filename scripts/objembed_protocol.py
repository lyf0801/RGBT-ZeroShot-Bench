"""Native REC prompts, score composition and first-maximum box mapping."""
import math
import torch
import torch.nn.functional as F


def text_prompt(expression):
    return 'Find an object that matches the given caption. %s <local_text>' % expression


def image_prompt(count,use_two_tokens):
    objects=''.join('Object %d: <object><object>. ' % j for j in range(count))
    if use_two_tokens==0:
        objects=objects+'The global image is <global>'
    elif use_two_tokens==1:
        objects='The global image is <global>. '+objects+'The global image is <global>'
    else:
        objects='The coarse global image is <global>. '+objects+' The detailed global image is <global>. '
    return ('Locate the specific object being described by analyzing its unique instance-level attributes, '
            'its spatial position, and its relationship with surrounding objects. '+objects)


def score_candidates(query,objects,quality,log_scale,bias):
    # Order, precision and CPU transfer match infer_objembed.py --task rec.
    objects=F.normalize(objects,dim=-1)
    query=F.normalize(query,dim=-1)
    scores=query @ objects.transpose(-1,-2)
    scores=scores*log_scale.exp()
    scores=scores+bias
    semantic=scores.float().sigmoid().cpu().flatten()
    quality=quality.cpu().flatten()
    return semantic*quality,semantic


def validate_selection(result):
    boxes,scores=result['candidate_boxes'],result['candidate_scores']
    if len(boxes)!=len(scores):raise ValueError('Proposal/score length mismatch')
    if not boxes:
        return dict(pred_xyxy=None,selected_indices=[],parse_error='No native proposal')
    if not all(math.isfinite(v) for v in scores):raise ValueError('Nonfinite REC score')
    index=scores.index(max(scores))  # Native CPU torch.argmax returns first tie.
    if result['selected_index']!=index:raise ValueError('Native first-maximum selection mismatch')
    pred=boxes[index]
    valid=len(pred)==4 and all(math.isfinite(v) for v in pred) and pred[2]>pred[0] and pred[3]>pred[1]
    return dict(pred_xyxy=pred if valid else None,selected_indices=[index],
                parse_error=None if valid else 'Degenerate native prediction')
