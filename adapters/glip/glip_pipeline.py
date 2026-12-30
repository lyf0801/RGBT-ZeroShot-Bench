"""The original GLIP preprocessing pipeline."""
def pipeline(short_edge, max_edge, training):
    steps = [dict(type='LoadRGBTImageFromFile'),
             dict(type='LoadAnnotations', with_bbox=True)]
    if training:
        steps.append(dict(type='GTBoxSubOne_GLIP'))
    steps.append(dict(type='RGBTResize', scale=(max_edge, short_edge),
                      keep_ratio=True, backend='pillow'))
    if training:
        steps.append(dict(type='RGBTGroundingRandomFlip', prob=0.5))
    steps.append(dict(type='PackRGBTGroundingInputs'))
    return steps
