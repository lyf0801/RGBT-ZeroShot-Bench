"""Run the unmodified official UFO MMDetection REC model and test pipeline."""
import contextlib
import copy
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import torch

CONFIG = 'configs/UFO-InternVL2_5-8B/internvl2_5_8b_rec_ft_2w.py'


class Runtime:
    def __init__(self, checkpoint, device, root, log_dir=None):
        from mmengine.config import Config
        from mmengine.dataset import Compose, pseudo_collate
        from transformers import AutoModel
        from mmdet.utils import register_all_modules
        from mmdet.registry import MODELS
        from ufo_integrity_zenith import DELTA

        if not str(device).startswith('cuda'):
            raise ValueError('The official UFO inference path requires CUDA')
        torch.cuda.set_device(torch.device(device))
        register_all_modules()
        checkpoint, root = Path(checkpoint), Path(root)
        cfg = Config.fromfile(str(root / 'vendor/UFO_zenith' / CONFIG))
        model_cfg = copy.deepcopy(cfg.model)
        model_cfg.backbone.name_or_path = str(checkpoint / 'base')
        model_cfg.tokenizer.name_or_path = str(checkpoint / 'base')
        model_cfg.backbone.local_files_only = True
        model_cfg.tokenizer.local_files_only = True
        # Author's issue #6: custom bidirectional visual attention needs eager.
        model_cfg.backbone.use_flash_attn = False
        model_cfg.backbone.low_cpu_mem_usage = True
        base_loading = []
        original_load = AutoModel.from_pretrained

        def observed_load(*args, **kwargs):
            model, info = original_load(*args, **kwargs, output_loading_info=True)
            base_loading.append(info)
            return model

        log_dir = Path(log_dir or checkpoint)
        log_dir.mkdir(parents=True, exist_ok=True)
        print('Loading official InternVL2.5 base and UFO REC-ft delta', flush=True)
        with (log_dir / 'native_constructor.log').open('w') as log:
            with contextlib.redirect_stdout(log), patch.object(AutoModel, 'from_pretrained', observed_load):
                self.model = MODELS.build(model_cfg)
        if len(base_loading) != 1 or any(base_loading[0].get(k) for k in
                ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError(f'Incomplete official base loading: {base_loading}')
        state = torch.load(checkpoint / DELTA, map_location='cpu', weights_only=False)
        if 'state_dict' in state:
            state = state['state_dict']
        expected_delta = {n for n, p in self.model.named_parameters() if p.requires_grad}
        missing_delta = sorted(expected_delta - state.keys())
        if missing_delta:
            raise RuntimeError(f'Official REC delta lacks trained parameters: {missing_delta}')
        result = self.model.load_state_dict(state, strict=False)
        if result.unexpected_keys or any('lora' in k for k in result.missing_keys):
            raise RuntimeError(f'Unexpected REC delta loading: {result}')
        self.loading = dict(base_loading=base_loading[0], delta_tensor_count=len(state),
            required_delta_parameters=len(expected_delta), missing_trained_parameters=missing_delta,
            unexpected_delta_keys=result.unexpected_keys,
            frozen_base_keys_omitted_from_delta=result.missing_keys,
            model_config=Config(dict(model=model_cfg)).to_dict(),
            parameters_dtype=str(next(self.model.parameters()).dtype),
            autocast_dtype=str(self.model.dtype))
        del state
        self.model.eval().requires_grad_(False).to(device)
        self.pipeline = Compose(cfg.grounding_test_pipeline)
        self.collate = pseudo_collate
        self.device = device
        self.capture = {}
        head = self.model.task_specific_heads['grounding_head']
        original_predict = head._predict_single

        def observe_prediction(logits, ids, img_meta, rescale=True, tokenizer=None):
            self.capture['raw_responses'] = tokenizer.batch_decode(ids)
            self.capture['generated_token_ids'] = ids.detach().cpu().tolist()
            self.capture['generated_token_probabilities'] = logits.float().detach().cpu().tolist()
            return original_predict(logits, ids, img_meta, rescale, tokenizer)

        head._predict_single = observe_prediction

        def observe_pixels(module, inputs, kwargs):
            pixels = inputs[0] if inputs else kwargs['pixel_values']
            self.capture['vision_tensor_shape'] = list(pixels.shape)
            self.capture['vision_tensor_dtype'] = str(pixels.dtype)

        self.model.backbone.vision_model.register_forward_pre_hook(observe_pixels, with_kwargs=True)

    @torch.inference_mode()
    def __call__(self, image_path, phrase):
        # Only path and text go into native preprocessing; no GT is supplied.
        data = self.pipeline(dict(img_path=str(image_path), text=phrase))
        sample = data['data_samples']
        if any('gt' in key for key in sample.keys()):
            raise RuntimeError('Unexpected GT field in inference input')
        self.capture = dict(cleaned_expression=sample.text,
            native_prompt=self.model.task_specific_heads['grounding_head'].get_conversations([sample], False)[0],
            pipeline_tensor_shape=list(data['inputs'].shape),
            scale_factor=list(map(float, sample.scale_factor)))
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        output = self.model.test_step(self.collate([data]))[0]
        torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - start
        boxes = output.pred_bboxes.float().cpu().tolist()
        if len(boxes) != 1:
            raise RuntimeError(f'Official REC expected a single box, got {len(boxes)}')
        box = boxes[0]
        valid = all(math.isfinite(x) for x in box) and box[2] > box[0] and box[3] > box[1]
        return dict(pred_xyxy=box if valid else None, candidate_boxes=boxes,
            raw_response=self.capture['raw_responses'][0], inference_seconds=seconds,
            native_trace=self.capture,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
