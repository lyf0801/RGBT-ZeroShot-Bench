"""Inference-only modality controls; no changes to the trained GLIP-L model."""
from mmdet.registry import MODELS

from .model import DualGLIP


@MODELS.register_module()
class ZeroShotGLIP(DualGLIP):
    """Use one original visual path or the mean of two pretrained paths.

The evaluator accepts only checksum-verified original GLIP checkpoints and
freezes all parameters. Single-modality modes bypass the unused tower; feeding
zeros into a second tower and averaging would NOT be a single-modality test.
"""

    def __init__(self, input_mode='rgbt', **kwargs):
        super().__init__(**kwargs)
        self.set_input_mode(input_mode)

    def set_input_mode(self, input_mode):
        if input_mode not in ('rgb', 't', 'rgbt'):
            raise ValueError('input_mode must be rgb, t, or rgbt')
        self.input_mode = input_mode

    def extract_feat(self, batch_inputs):
        if self.training:
            raise RuntimeError('ZeroShotGLIP requires eval mode; training is disabled')
        if batch_inputs.ndim != 4 or batch_inputs.shape[1] != 6:
            raise ValueError('ZeroShotGLIP requires N x 6 x H x W paired inputs')
        if self.input_mode == 'rgb':
            return self.neck(self.backbone(batch_inputs[:, :3]))
        if self.input_mode == 't':
            return self.neck_ir(self.backbone_ir(batch_inputs[:, 3:]))
        if self.input_mode != 'rgbt':
            raise ValueError('input_mode must be rgb, t, or rgbt')
        return super().extract_feat(batch_inputs)
