"""Official Youtu-VL REC path with frozen RGB/T visual-token summation."""
import time
from pathlib import Path
from types import MethodType

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
from youtuvl_runtime_zenith import PROMPT, parse_boxes


def install_merger_fusion(model, runtime):
    merger = model.merger
    original_merger = merger.forward
    runtime.original_merger_forward = original_merger

    def fused_merger(_module, rgb_features, spatial_shapes):
        rgb_tokens = original_merger(rgb_features, spatial_shapes)
        thermal_tokens = runtime.pending_thermal_features
        if thermal_tokens is None:
            raise RuntimeError('Thermal visual features were not prepared for RGB-T fusion')
        if (rgb_tokens.shape != thermal_tokens.shape or rgb_tokens.dtype != thermal_tokens.dtype
                or rgb_tokens.device != thermal_tokens.device):
            raise RuntimeError('RGB/T native merger output metadata differs')
        runtime.fusion_metadata['rgb_merged_shape'] = list(rgb_tokens.shape)
        runtime.fusion_metadata['thermal_merged_shape'] = list(thermal_tokens.shape)
        fused = rgb_tokens + thermal_tokens
        if not torch.isfinite(fused).all():
            raise ValueError('Non-finite RGB-T visual tokens')
        runtime.fusion_metadata['fusion_calls'] += 1
        runtime.fusion_metadata['raw_sum_exact'] = torch.equal(fused, rgb_tokens + thermal_tokens)
        runtime.current_fused_features = fused
        return fused

    merger.forward = MethodType(fused_merger, merger)


class Runtime:
    def __init__(self, checkpoint, device, root=None):
        from transformers import AutoProcessor, AutoModelForCausalLM
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        model, info = AutoModelForCausalLM.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2',
            device_map={'': str(self.device)}, trust_remote_code=True, local_files_only=True,
            output_loading_info=True)
        bad = {k: info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs') if info.get(k)}
        if bad:
            raise RuntimeError(f'Youtu-VL checkpoint did not load strictly: {bad}')
        self.model = model.eval().requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(str(checkpoint), use_fast=True,
                                                       trust_remote_code=True, local_files_only=True)
        self.pending_thermal_features = None
        self.current_fused_features = None
        self.fusion_metadata = {}
        install_merger_fusion(self.model, self)
        self.loading = dict(loading_info=info, model_class=type(model).__name__,
            parameter_count=sum(p.numel() for p in model.parameters()), dtype=str(model.dtype),
            attention=model.config._attn_implementation, quantization=False, cpu_offload=False,
            image_processor=self.processor.image_processor.to_dict(),
            generation_config=model.generation_config.to_dict(),
            fusion='same frozen SigLIP2 encoder and native merger; RGB+T after merger, before language image-token scatter')
        if self.model.generation_config.do_sample:
            raise ValueError('Pinned official demo expects native greedy generation config')

    def __call__(self, rgb_path, thermal_path, expression, thermal_pixel_sha256):
        with Image.open(rgb_path) as image:
            width, height = image.size
        with Image.open(thermal_path) as image:
            if image.size != (width, height):
                raise ValueError(f'RGB/T original dimensions differ: {(width, height)} vs {image.size}')
        query = PROMPT.format(expression=expression)

        def inputs_for(path):
            messages = [
                {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a helpful assistant.'}]},
                {'role': 'user', 'content': [{'type': 'image', 'image': str(path)},
                                             {'type': 'text', 'text': query}]}]
            return self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt').to(self.device)

        rgb_inputs = inputs_for(rgb_path)
        thermal_inputs = inputs_for(thermal_path)
        if not torch.equal(rgb_inputs.input_ids, thermal_inputs.input_ids):
            raise RuntimeError('RGB/T processor produced different text/image token sequences')
        if not torch.equal(rgb_inputs.spatial_shapes, thermal_inputs.spatial_shapes):
            raise RuntimeError('RGB/T processor produced different spatial_shapes')
        for key in ('pixel_values', 'pixel_attention_mask'):
            if key in rgb_inputs and key in thermal_inputs and rgb_inputs[key].shape != thermal_inputs[key].shape:
                raise RuntimeError(f'RGB/T processor tensor shape differs for {key}')

        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            thermal_pixels = thermal_inputs.pixel_values.type(self.model.siglip2.dtype)
            thermal_visual = self.model.siglip2(
                thermal_pixels, thermal_inputs.pixel_attention_mask, thermal_inputs.spatial_shapes
            ).last_hidden_state
            # Cache T tokens once; the original generate path may rerun the RGB
            # visual tower on each decoding step because its checkpoint disables KV cache.
            self.pending_thermal_features = self.original_merger_forward(
                thermal_visual, thermal_inputs.spatial_shapes)
            self.fusion_metadata = dict(
                rgb_spatial_shapes=rgb_inputs.spatial_shapes.tolist(),
                thermal_spatial_shapes=thermal_inputs.spatial_shapes.tolist(),
                rgb_pixel_shape=list(rgb_inputs.pixel_values.shape),
                thermal_pixel_shape=list(thermal_inputs.pixel_values.shape),
                input_token_count=int(rgb_inputs.input_ids.shape[1]),
                thermal_pixel_sha256=thermal_pixel_sha256,
                fusion_calls=0,
                fusion='elementwise sum of RGB and T native post-merger image tokens before original language scatter')
            audit = dict(language_prefill_checks=0, first_decoder_checks=0)
            expected = None

            def check_language(_module, args, kwargs):
                nonlocal expected
                if audit['language_prefill_checks']:
                    return
                hidden = kwargs.get('inputs_embeds')
                if hidden is None or hidden.shape[1] != rgb_inputs.input_ids.shape[1]:
                    raise ValueError('Missing native RGB-T language prefill')
                fused = self.current_fused_features
                if fused is None or self.fusion_metadata['fusion_calls'] != 1:
                    raise ValueError('Language prefill preceded RGB-T visual fusion')
                native = self.model.get_input_embeddings()(rgb_inputs.input_ids)
                mask = (rgb_inputs.input_ids == self.model.config.image_token_id).unsqueeze(-1).expand_as(native)
                expected = native.masked_scatter(mask, fused.to(native.dtype).unsqueeze(0))
                if not torch.equal(hidden, expected):
                    raise ValueError('Actual language embeddings differ from native text plus RGB-T visual sum')
                if not torch.equal(kwargs.get('attention_mask'), rgb_inputs.attention_mask):
                    raise ValueError('Native prefill attention mask changed')
                audit.update(language_prefill_checks=1, actual_language_embeddings_exact=True,
                             native_text_slots_exact=True, native_attention_mask_exact=True)

            def check_decoder(_module, args, kwargs):
                if audit['first_decoder_checks']:
                    return
                hidden = args[0] if args else kwargs.get('hidden_states')
                if expected is None or not torch.equal(hidden, expected):
                    raise ValueError('First decoder did not receive native fused prefill embeddings')
                audit.update(first_decoder_checks=1, actual_first_decoder_embeddings_exact=True)

            handles = [self.model.model.register_forward_pre_hook(check_language, with_kwargs=True),
                       self.model.model.layers[0].register_forward_pre_hook(check_decoder, with_kwargs=True)]
            try:
                generated = self.model.generate(**rgb_inputs, temperature=0.1, top_p=0.001,
                    repetition_penalty=1.05, max_new_tokens=4096, img_input=str(rgb_path), use_crf=True)
                if audit['language_prefill_checks'] != 1 or audit['first_decoder_checks'] != 1:
                    raise ValueError(f'Missing actual RGB-T decoder verification: {audit}')
            finally:
                for handle in handles:
                    handle.remove()
                self.pending_thermal_features = None
                self.current_fused_features = None
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        self.pending_thermal_features = None
        answer_ids = generated[:, rgb_inputs.input_ids.shape[1]:]
        response = self.processor.batch_decode(answer_ids, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)[0]
        return dict(**parse_boxes(response), response=response, query=query,
            original_size=[width, height], **self.fusion_metadata,
            fusion_audit=audit,
            output_tokens=int(answer_ids.shape[1]), generation_seconds=elapsed,
            process_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            process_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))

