"""Load the released Pink adapters over the unmodified official Llama2 base."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'vendor/Pink-official'))


def load_model(checkpoint, base, device, output):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    import pink
    from pink.datasets.BaseDataset import BaseDataset
    config = AutoConfig.from_pretrained(checkpoint, use_cache=True, local_files_only=True)
    if config.crop_size != 224 or config.num_patches != 256:
        raise ValueError('Unexpected official Pink image configuration')
    config.llama_path = str(base)
    config.clip_path = str(ROOT/'checkpoints/clip-vit-large-patch14')
    index = json.loads((base/'model.safetensors.index.json').read_text())
    state = {}
    for shard in sorted(set(index['weight_map'].values())):
        state.update(load_file(str(base/shard)))
    # Make the constructor's separately loaded CLIP weights explicit in the
    # outer state dict as well. This removes ambiguous nested-loader missing-key
    # warnings and prevents any Transformers initialization from replacing them.
    clip = torch.load(ROOT/'checkpoints/clip-vit-large-patch14/pytorch_model.bin',
        map_location='cpu', weights_only=True)
    vision_state = {'vision_model.'+k:v for k,v in clip.items()
                    if k.startswith('vision_model.') and not k.endswith('.position_ids')}
    state.update(vision_state)
    adapters = torch.load(checkpoint/'saved_parameters.pth', map_location='cpu', weights_only=True)
    state.update(adapters)  # Official replacement/merge, not additive deltas.
    model, info = AutoModelForCausalLM.from_pretrained(None, config=config,
        state_dict=state, output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys') or info.get('error_msgs'):
        raise RuntimeError(f'Unresolved checkpoint parameters: {info}')
    actual = model.state_dict()
    for name, value in vision_state.items():
        if not torch.equal(actual[name], value.to(actual[name].dtype)):
            raise RuntimeError(f'CLIP base weight mismatch after loading: {name}')
    for name, param in model.model.named_parameters():
        if 'adapter_' not in name or 'lora_' not in name:
            param.data = param.data.half()
    model.lm_head.to(torch.float16)
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False,
        padding_side='left', local_files_only=True)
    dataset = BaseDataset.__new__(BaseDataset)
    dataset.multimodal_cfg = dict(image_size=224, crop_size=224)
    transform = dataset._construct_transforms()
    audit = dict(loading_info=info, active_parameter_count=sum(p.numel() for p in model.parameters()),
        dtype_counts={str(dtype):sum(p.numel() for p in model.parameters() if p.dtype == dtype)
                      for dtype in {p.dtype for p in model.parameters()}},
        adapter_key_count=len(adapters), loaded_base_key_count=len(index['weight_map']),
        clip_base_keys_verified=len(vision_state),
        num_patches=config.num_patches, crop_size=config.crop_size)
    (output/'model_runtime.json').write_text(json.dumps(audit, indent=2)+'\n')
    return tokenizer, model, transform
