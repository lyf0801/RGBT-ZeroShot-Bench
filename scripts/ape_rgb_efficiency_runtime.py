"""APE RGB efficiency adapter preserving the accepted historical FP32 forward.

No timing/profiling defaults are selected here. The efficiency driver must own
the workload and instrumentation settings. Original RGB/T
evaluators, vendor code and saved outputs are read-only.
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def expression(record):
    """Exact accepted APE RGB/T expression preprocessing, including whitespace."""
    return str(record[3]).replace('\n', ' ').strip()


def selected_box(output):
    """Exact accepted APE RGB highest-score instance and CPU conversion."""
    pred = None
    score = None
    inst = output.get('instances')
    if inst is not None and len(inst) > 0:
        j = int(inst.scores.argmax())
        pred = [float(x) for x in inst.pred_boxes.tensor[j].cpu()]
        score = float(inst.scores[j].cpu())
    return pred, score


class Runtime:
    def __init__(self, device):
        # All imports use the original APE FP32 dependency paths established
        # by its dedicated efficiency bootstrap; no package-version fallback.
        import torch
        from detectron2.config import LazyConfig
        from ape.engine.defaults import DefaultPredictor
        import evaluate_ape as baseline

        self.torch = torch
        self.baseline = baseline
        config = baseline.CONFIG
        checkpoint = baseline.WEIGHT
        if baseline.sha256(checkpoint) != '3548f41a3238148180e08fd4b16c71f4abc3ac3caf9c8434444462d1bdb7f965':
            raise ValueError('APE checkpoint differs from accepted FP32 RGB/T')
        if baseline.sha256(config) != '35e486271a18506ac381968658ddda7478c371550a180a634a4a35968af9f032':
            raise ValueError('APE LazyConfig differs from accepted FP32 RGB/T')
        cfg = LazyConfig.load(str(config))
        cfg.train.init_checkpoint = str(checkpoint.resolve())
        cfg.train.device = device
        if 'model_language' in cfg.model:
            cfg.model.model_language.cache_dir = None
            cfg.model.model_language.dtype = 'float32'
        cfg.model.model_vision.test_score_thresh = 0.0
        self.predictor = DefaultPredictor(cfg)
        floating = {str(value.dtype) for value in self.predictor.model.parameters()
                    if value.is_floating_point()}
        if floating != {'torch.float32'}:
            raise ValueError(f'Expected FP32 model parameters, got {floating}')
        self.parameter_dtypes = sorted(floating)

    def __call__(self, decoded_bgr_image, original_record):
        # The caller decodes with cv2.IMREAD_COLOR before the timing boundary.
        # Native DefaultPredictor owns preprocessing, model execution and
        # native image-coordinate postprocessing; keep its unmodified call.
        with self.torch.inference_mode():
            output = self.predictor(decoded_bgr_image, expression(original_record))
        return selected_box(output)
