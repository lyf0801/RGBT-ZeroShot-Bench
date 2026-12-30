"""Frozen current GLIP-L backend: shared FPN raw sum before native VL fusion.

This is a project RGB-T adaptation of the retained OpenMMLab REC adapter,
not a claim of Microsoft-native RGB-T/REC equivalence.
"""
from types import MethodType
import torch


class SharedFPNRawSum:
    def __init__(self, model):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Frozen eval model required')
        self.model = model
        self.original = model.extract_feat
        self.last = None
        self.audit = False
        self.calls = 0
        self.consumer_checks = 0
        self.handle = None

    def install(self):
        if self.handle is not None:
            raise RuntimeError('Fusion already installed')
        def extract(model, inputs):
            if model.training or inputs.ndim != 4 or inputs.shape[1] != 6:
                raise ValueError('Expected frozen eval N x 6 x H x W paired input')
            # Deliberately reuse the SAME modules; copied *_ir modules stay unused.
            rgb = model.neck(model.backbone(inputs[:, :3]))
            thermal = model.neck(model.backbone(inputs[:, 3:]))
            fused = raw_sum(rgb, thermal)
            self.calls += 1
            self.last = dict(fused=fused)
            if self.audit:
                self.last.update(rgb=rgb, thermal=thermal, inputs=inputs.detach().clone())
            return fused
        self.model.extract_feat = MethodType(extract, self.model)
        def consumer(module, args):
            if self.last is None or len(args[0]) != 5:
                raise RuntimeError('Native VL consumer missing visual sum')
            if any(actual is not expected for actual, expected in zip(args[0], self.last['fused'])):
                raise RuntimeError('Native VL head did not receive exact fused tensors')
            self.consumer_checks += 1
        self.handle = self.model.bbox_head.register_forward_pre_hook(consumer)
        return self

    def remove(self):
        self.model.extract_feat = self.original
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.last = None


def raw_sum(rgb, thermal):
    if len(rgb) != 5 or len(thermal) != 5:
        raise ValueError('GLIP-L requires five matching FPN levels')
    if any(r.shape != t.shape or r.dtype != t.dtype or r.device != t.device
           for r, t in zip(rgb, thermal)):
        raise ValueError('Paired FPN geometry/dtype/device mismatch')
    return tuple(r + t for r, t in zip(rgb, thermal))
