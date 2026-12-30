"""Use the same VisCoT scoring coordinates as the released RGB, T and RGB-T rows."""
from rec_offline_alignment_policy import viscot_author_box, viscot_padded_gt
from verify_mllm_zero_shot import box_iou_float32


def score_response(text, width, height, gt):
    pred, padded = viscot_author_box(text, width, height)
    padded_gt = viscot_padded_gt(gt, width, height)
    iou = float(box_iou_float32(padded, padded_gt)) if pred is not None else 0.0
    return dict(pred_xyxy=pred, gt_xyxy=gt, iou=iou,
                scoring_pred_xyxy=padded, scoring_gt_xyxy=padded_gt,
                scoring_space='official square-padded original-resolution canvas')

