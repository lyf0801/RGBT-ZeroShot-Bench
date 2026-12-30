"""Apply the released single-region policy while retaining all upstream tags."""
from rec_offline_alignment_policy import first_selected_box, raw_selected_indices


def select_region(response, candidates):
    raw = raw_selected_indices(response)
    return dict(raw_selected_indices=raw, selected_index=raw[0] if raw else None,
                pred_xyxy=first_selected_box(raw, candidates))

