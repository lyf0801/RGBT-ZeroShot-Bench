"""Frozen GroundingGPT RGB-T: native CLIP336/projector raw A+B before Llama."""
import contextlib
from pathlib import Path
import tempfile
import sys

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT)]
from groundinggpt_runtime import GroundingGPTRuntime as NativeRuntime


def raw_sum(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError('Paired native projected tensors differ in shape/dtype/device')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Nonfinite native projected feature')
    result = a + b
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite raw feature sum')
    return result


def validate_pair(rgb_path, thermal):
    if thermal.dtype != np.uint8 or thermal.ndim != 3 or thermal.shape[2] != 3:
        raise ValueError('Thermal requires stored uint8 first channel repeated3')
    with Image.open(rgb_path) as image:
        if image.size != (thermal.shape[1], thermal.shape[0]):
            raise ValueError('Original RGB/T dimensions differ')
    if not (np.array_equal(thermal[...,0],thermal[...,1]) and
            np.array_equal(thermal[...,0],thermal[...,2])):
        raise ValueError('Thermal channels differ')


@contextlib.contextmanager
def capture_loading(records):
    # Ask the unchanged native HF loader for its diagnostics, then restore its
    # original return type. Constructor, state loading and precision are unchanged.
    from transformers import PreTrainedModel
    original = PreTrainedModel.__dict__['from_pretrained']
    native = original.__func__
    def wrapped(cls, *args, **kwargs):
        wanted = kwargs.get('output_loading_info', False)
        kwargs['output_loading_info'] = True
        model, info = native(cls, *args, **kwargs)
        records.append(dict(model_class=cls.__name__,source=str(args[0]) if args else '',**info))
        return (model, info) if wanted else model
    PreTrainedModel.from_pretrained = classmethod(wrapped)
    try:
        yield
    finally:
        PreTrainedModel.from_pretrained = original


class Runtime(NativeRuntime):
    def __init__(self, checkpoint, device='cuda:0', tmpdir=None):
        records = []
        with capture_loading(records):
            super().__init__(checkpoint, device)
        main = [r for r in records if r['model_class'] == 'LEGOLlamaForCausalLM']
        if len(main) != 1:
            raise ValueError('Native GroundingGPT main checkpoint loading diagnostics absent')
        bad = {k:main[0].get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs'] if main[0].get(k)}
        if bad:
            raise ValueError('Main GroundingGPT checkpoint mismatch: '+str(bad))
        self.loading['native_loading_diagnostics'] = records
        self.tmpdir = tmpdir or ROOT/'runs/task_tmp/groundinggpt_rgbt'
        Path(self.tmpdir).mkdir(parents=True,exist_ok=True)
        self.capture = False
        self.captured = None
        self.last_fusion_audit = {}

    def pixels(self, path):
        from lego.mm_utils import load_image_square
        image = load_image_square(str(path), self.processor)
        return self.processor.preprocess(image,return_tensors='pt')['pixel_values'].half().to(self.device)

    def native(self, path, expression, seed):
        return super().__call__(path, expression, seed)

    @torch.inference_mode()
    def __call__(self, rgb_path, thermal, expression, seed):
        validate_pair(rgb_path, thermal)
        core = self.model.get_model()
        tower = core.vision_tower[0]
        projector = core.mm_vision_projector
        native_projector = projector.forward
        audit = dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,
                     dummy_projector_calls=0,language_prefill_calls=0)
        state = {}
        handles = []
        with tempfile.TemporaryDirectory(prefix='pair_',dir=self.tmpdir) as td:
            t_path = Path(td)/'thermal.png'
            Image.fromarray(thermal).save(t_path)
            t_pixels = self.pixels(t_path)
            if list(t_pixels.shape) != [1,3,336,336] or t_pixels.dtype != torch.float16:
                raise ValueError('Native GroundingGPT CLIP336/FP16 input contract changed')

            def vision_input(module, args):
                audit['rgb_encoder_calls'] += 1
                if self.capture:
                    state['rgb_pixels'] = args[0].detach().clone()

            def fuse(features):
                # The author also projects a 2D all-zero dummy. Keep that call
                # unchanged; only the real 3D image patch sequence is fused.
                if features.ndim == 2:
                    audit['dummy_projector_calls'] += 1
                    return native_projector(features)
                if list(features.shape) != [1,576,1024] or audit['fusion_calls']:
                    raise ValueError('Unexpected/repeated real visual projector call')
                a = native_projector(features)
                handles[0].remove()
                hidden = tower(t_pixels,output_hidden_states=True).hidden_states[core.config.mm_vision_select_layer][:,1:]
                audit['thermal_encoder_calls'] += 1
                b = native_projector(hidden)
                fused = raw_sum(a,b)
                audit.update(fusion_calls=1,raw_sum_exact=torch.equal(fused,a+b),
                             feature_shape=list(fused.shape),feature_dtype=str(fused.dtype),
                             input_shape=list(t_pixels.shape),input_dtype=str(t_pixels.dtype))
                state['fused'] = fused
                if self.capture:
                    state.update(rgb_features=a.detach().clone(),thermal_features=b.detach().clone(),
                                 fused=fused.detach().clone(),thermal_pixels=t_pixels.detach().clone())
                return fused

            def core_input(module,args,kwargs):
                ids = kwargs.get('input_ids',args[0] if args else None)
                if ids is not None and ids.shape[1] > 1:
                    if 'ids' in state:
                        raise ValueError('Unexpected repeated language prefill')
                    state['ids'] = ids.detach().clone()

            def language_input(module,args,kwargs):
                hidden = args[0] if args else kwargs['hidden_states']
                if hidden.shape[1] == 1:
                    return
                ids = state['ids']
                mask = ids == tower.config.im_patch_token
                if int(mask.sum()) != 576 or tuple(hidden.shape) != (*ids.shape,4096):
                    raise ValueError('Native language image-token geometry changed')
                original = core.embed_tokens(ids)
                image_exact = torch.equal(hidden[mask],state['fused'].reshape(576,4096))
                text_exact = torch.equal(hidden[~mask],original[~mask])
                if not image_exact or not text_exact:
                    raise ValueError('Actual language consumer did not receive exact raw sum/native text')
                audit.update(language_prefill_calls=audit['language_prefill_calls']+1,
                             language_image_slots_exact=image_exact,nonimage_slots_native=text_exact)
                if self.capture:
                    state.update(language_input=hidden.detach().clone(),native_embeddings=original.detach().clone())

            handles.append(tower.register_forward_pre_hook(vision_input))
            handles.append(core.register_forward_pre_hook(core_input,with_kwargs=True))
            handles.append(core.layers[0].register_forward_pre_hook(language_input,with_kwargs=True))
            projector.forward = fuse
            try:
                result = super().__call__(rgb_path,expression,seed)
            finally:
                projector.forward = native_projector
                for handle in handles:
                    handle.remove()
            for key in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','dummy_projector_calls','language_prefill_calls']:
                if audit[key] != 1:
                    raise ValueError(f'Native RGB-T call count mismatch: {key}={audit[key]}')
            self.last_fusion_audit = audit
            self.captured = state if self.capture else None
            result['fusion_audit'] = audit
            return result
