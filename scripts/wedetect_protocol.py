"""Native WeDetect-Ref prompt and highest-score single-box output."""
import math


def build_prompt(expression):
    return f'Please detect the "{expression}" in the image'


def select_box(candidate_boxes, candidate_scores):
    if len(candidate_boxes) != len(candidate_scores):
        raise ValueError('Proposal/score length mismatch')
    if not candidate_boxes:
        return dict(pred_xyxy=None,selected_indices=[],parse_error='No native proposal')
    if not all(math.isfinite(s) for s in candidate_scores):
        raise ValueError('Nonfinite classifier scores')
    # Retain native CUDA torch.topk selection in runtime; unique maximum is
    # independently checked during resume. BF16 scores can contain ties.
    maximum=max(candidate_scores)
    return [i for i,s in enumerate(candidate_scores) if s==maximum]


def validate_selection(result):
    boxes,scores=result['candidate_boxes'],result['candidate_scores']
    maxima=select_box(boxes,scores)
    if not boxes:
        return maxima
    index=result['selected_index']
    if index not in maxima:
        raise ValueError('Selected candidate is not a native highest-score box')
    pred=boxes[index]
    valid=len(pred)==4 and all(math.isfinite(v) for v in pred) and pred[2]>pred[0] and pred[3]>pred[1]
    return dict(pred_xyxy=pred if valid else None,selected_indices=[index],
                parse_error=None if valid else 'Degenerate native prediction')
