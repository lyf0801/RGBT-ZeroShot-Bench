"""Frozen native InternVL extract_feature(A)+extract_feature(B), one native chat.

No changes to checkpoint code or to existing single-modal evaluators/environments.
The temporary instance hooks are restored even on failure; a serial lock protects
the model. All tiles and the thumbnail participate, after native pixel shuffle/mlp1.
"""
import importlib
import os
import threading
import hashlib
import inspect
from pathlib import Path
import torch
from PIL import Image
from internvl_rgbt_spec import ROOT, SPECS, GENERATION, build_prompt, dependencies

def instance_restore(obj, name, had_attribute, value):
    if had_attribute:
        setattr(obj, name, value)
    else:
        delattr(obj, name)

class Runtime:
    def __init__(self, key, device='cuda:0'):
        dependencies(key)
        from transformers import AutoModel, AutoTokenizer
        self.key, self.device, self.spec = key, device, SPECS[key]
        self.preprocess = importlib.import_module(key+'_preprocess')
        self.decode = importlib.import_module('evaluate_'+key).decode_boxes
        cp = ROOT/'checkpoints'/self.spec['checkpoint']
        # Tokenizer/dependency failures must happen BEFORE expensive weight loading.
        self.tokenizer = AutoTokenizer.from_pretrained(str(cp), trust_remote_code=True,
            use_fast=False, local_files_only=True)
        self.model, self.loading = AutoModel.from_pretrained(str(cp),
            torch_dtype=torch.bfloat16, trust_remote_code=True,
            use_flash_attn=self.spec['flash'], low_cpu_mem_usage=True,
            local_files_only=True, output_loading_info=True)
        if any(self.loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError('Strict native checkpoint load failed: '+repr(self.loading))
        self.model = self.model.eval().requires_grad_(False).to(device)
        self.remote_sources = {}
        for module in (self.model,self.model.vision_model,self.model.language_model):
            source = Path(inspect.getfile(type(module)))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            original = cp/source.name
            if original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Cached remote code differs from pinned checkpoint: '+source.name)
            self.remote_sources[type(module).__name__] = dict(name=source.name,sha256=digest,
                checked_against_checkpoint=original.is_file())
        c = self.model.config
        self.image_size = c.force_image_size or c.vision_config.image_size
        if not (self.image_size == 448 and c.use_thumbnail and c.dynamic_image_size
                and c.max_dynamic_patch == 12 and c.downsample_ratio == .5
                and c.ps_version == 'v2' and c.select_layer == -1
                and self.model.template == self.spec['template']
                and not c.use_backbone_lora and not c.use_llm_lora):
            raise RuntimeError('Native checkpoint visual/chat contract differs')
        self.attention = self._attention()
        self.lock = threading.Lock()
        self.last_debug = None

    def _attention(self):
        vision = [l.attn for l in self.model.vision_model.encoder.layers]
        language = self.model.language_model.model.layers
        attention = dict(vision_layers=len(vision), vision_flash_layers=sum(bool(getattr(l,'use_flash_attn',False)) for l in vision),
            language_layers=len(language),language_attention_classes=sorted({type(getattr(l,'attention',getattr(l,'self_attn',None))).__name__ for l in language}))
        if self.spec['flash']:
            import flash_attn
            count = sum(type(l.attention).__name__=='InternLM2FlashAttention2' for l in language)
            attention.update(flash_attention_version=flash_attn.__version__,language_flash_layers=count,
                language_implementation=self.model.language_model.config.attn_implementation)
            if not (len(vision)==attention['vision_flash_layers'] and count==len(language)
                    and attention['language_implementation']=='flash_attention_2'):
                raise RuntimeError('Native FlashAttention not active in every layer')
        elif attention['vision_flash_layers'] or any('Flash' in n for n in attention['language_attention_classes']):
            raise RuntimeError('Current single-modal eager attention was not preserved')
        return attention

    def pixels(self, image):
        transform = self.preprocess.build_transform(self.image_size)
        tiles = self.preprocess.dynamic_preprocess(image, image_size=self.image_size,
            use_thumbnail=True, max_num=12)
        return torch.stack([transform(tile) for tile in tiles]).to(device=self.device,dtype=torch.bfloat16)

    @torch.inference_mode()
    def native(self, image, expression):
        _, prompt = build_prompt(expression)
        response = self.model.chat(self.tokenizer,self.pixels(image),prompt,dict(GENERATION))
        pred,error = self.decode(response,*image.size)
        return dict(response=response,pred_xyxy=pred,parse_error=error,prompt=prompt)

    @torch.inference_mode()
    def __call__(self, rgb, thermal, expression):
        if rgb.size!=thermal.size or rgb.mode!='RGB' or thermal.mode!='RGB':
            raise ValueError('RGB/T must be same-size original RGB-mode images')
        phrase,prompt = build_prompt(expression)
        a,b = self.pixels(rgb),self.pixels(thermal)
        if a.shape!=b.shape:
            raise ValueError('Native paired tile layout differs')
        model,lm = self.model,self.model.language_model
        originals = [(model,'extract_feature'),(model,'generate'),(lm,'generate')]
        saved = [(obj,name,name in obj.__dict__,obj.__dict__.get(name)) for obj,name in originals]
        native_extract,native_generate,native_lm_generate = model.extract_feature,model.generate,lm.generate
        state = dict(rgb_encoder_calls=0,thermal_encoder_calls=0,fusion_calls=0,language_prefill_calls=0)
        tensors = {}

        def extract(pixels):
            if state['fusion_calls'] or not torch.equal(pixels,a):
                raise RuntimeError('Native chat attempted a second/different visual branch')
            x,y = native_extract(pixels),native_extract(b)
            if x.shape!=y.shape or x.dtype!=torch.bfloat16 or y.dtype!=torch.bfloat16:
                raise RuntimeError('Paired projected native features differ in layout/dtype')
            fused = x+y
            if not torch.isfinite(fused).all():
                raise RuntimeError('Nonfinite raw RGB+T projected features')
            tensors.update(rgb_features=x,thermal_features=y,fused=fused)
            state.update(rgb_encoder_calls=1,thermal_encoder_calls=1,fusion_calls=1,
                raw_sum_exact=bool(torch.equal(fused,x+y)),feature_shape=list(fused.shape),
                num_tiles=len(a),tokens_per_tile=model.num_image_token)
            return fused

        def generate(*args,**kwargs):
            if args or kwargs.get('visual_features') is not None:
                raise RuntimeError('Unexpected native chat input contract')
            tensors['input_ids'] = kwargs['input_ids'].clone()
            tensors['attention_mask'] = kwargs['attention_mask'].clone()
            return native_generate(**kwargs)

        def language_generate(*args,**kwargs):
            if args or 'fused' not in tensors:
                raise RuntimeError('Language decoding bypassed raw visual fusion')
            ids = tensors['input_ids']
            base = lm.get_input_embeddings()(ids)
            selected = ids==model.img_context_token_id
            fused = tensors['fused'].reshape(-1,base.shape[-1])
            actual = kwargs['inputs_embeds']
            state.update(image_slots=int(selected.sum()),language_image_slots_exact=bool(torch.equal(actual[selected],fused)),
                nonimage_slots_native=bool(torch.equal(actual[~selected],base[~selected])),
                native_attention_mask_equal=bool(torch.equal(kwargs['attention_mask'],tensors['attention_mask'])))
            if state['image_slots']!=fused.shape[0] or not all(state[k] for k in ['language_image_slots_exact','nonimage_slots_native','native_attention_mask_equal']):
                raise RuntimeError('Actual native LLM image/text inputs differ from raw sum contract')
            tensors['assembled_inputs'] = actual.clone()
            outputs = native_lm_generate(**kwargs)
            tensors['output_ids'] = outputs.detach().cpu().tolist()
            return outputs

        def prefill(module,args,kwargs):
            embeds = kwargs.get('inputs_embeds')
            if embeds is not None and embeds.shape[1]>1:
                state['language_prefill_calls'] += 1
                state['actual_decoder_prefill_exact'] = bool(torch.equal(embeds,tensors['assembled_inputs']))
                if state['language_prefill_calls']!=1 or not state['actual_decoder_prefill_exact']:
                    raise RuntimeError('Actual transformer prefill differs from assembled native inputs')

        with self.lock:
            hook = lm.model.register_forward_pre_hook(prefill,with_kwargs=True)
            try:
                model.extract_feature,model.generate,lm.generate = extract,generate,language_generate
                response = model.chat(self.tokenizer,a,prompt,dict(GENERATION))
                if any(state[k]!=1 for k in ['rgb_encoder_calls','thermal_encoder_calls','fusion_calls','language_prefill_calls']):
                    raise RuntimeError('Native encoder/fusion/decoder call counts differ')
            finally:
                hook.remove()
                for obj,name,had,value in saved:
                    instance_restore(obj,name,had,value)
        if os.environ.get('INTERNVL_RGBT_VERIFY')=='1':
            self.last_debug = {k:(v.detach().cpu() if isinstance(v,torch.Tensor) else v) for k,v in tensors.items()}
            self.last_debug.update(rgb_pixels=a.cpu(),thermal_pixels=b.cpu())
        pred,error = self.decode(response,*rgb.size)
        self.last_fusion_audit = state
        return dict(response=response,pred_xyxy=pred,parse_error=error,prompt=prompt,input_phrase=phrase,
            num_tiles=len(a),tile_size=self.image_size,generated_token_ids=tensors['output_ids'],
            rendered_prompt=self.tokenizer.decode(tensors['input_ids'][0],skip_special_tokens=False),fusion_audit=state)
