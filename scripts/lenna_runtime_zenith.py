"""Official Lenna chat.py inference; local paths and single-box benchmark adapter."""
import math
import sys
from pathlib import Path
import cv2
import torch
from transformers import AutoTokenizer, CLIPImageProcessor, AutoConfig

class DetectionTokenError(Exception):
    pass

class Runtime:
    def __init__(self, checkpoint, device, root):
        sys.path.insert(0,str(root/'vendor/Lenna_zenith'))
        from mmengine.registry import init_default_scope
        from mmdet.utils import register_all_modules
        register_all_modules(); init_default_scope('mmdet')
        from model.Lenna import LennaForCausalLM
        from model.grounding_dino import build_gdino_mmdet
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        # BERT is initialized by MMDetection, then overwritten by full Lenna weights.
        # Resolve the official identifier locally without changing its config/weights.
        from mmdet.models.language_models.bert import BertModel
        from mmengine.config import ConfigDict
        original_detector_constructor = build_gdino_mmdet.GroundingDINO
        def configured_detector(*args, **kwargs):
            return original_detector_constructor(*args, **ConfigDict(kwargs))
        build_gdino_mmdet.GroundingDINO = configured_detector
        original_bert_init = BertModel.__init__
        def local_bert_init(obj, *args, **kwargs):
            if kwargs.get('name') == 'bert-base-uncased':
                kwargs['name'] = str(root/'checkpoints/bert-base-uncased')
            return original_bert_init(obj, *args, **kwargs)
        BertModel.__init__ = local_bert_init
        print('[Lenna] Loading official FP32 checkpoint and tokenizer',flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), model_max_length=512,
            padding_side='right', use_fast=False, local_files_only=True)
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.det_id = self.tokenizer('[DET]', add_special_tokens=False).input_ids[0]
        config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True)
        config.mm_vision_tower = str(root/'checkpoints/clip-vit-large-patch14')
        config.vision_tower = config.mm_vision_tower
        try:
            model, loading = LennaForCausalLM.from_pretrained(str(checkpoint), config=config,
                add_pooling_layer=True, low_cpu_mem_usage=True, det_token_idx=self.det_id,
                torch_dtype=torch.float32, local_files_only=True, output_loading_info=True)
        finally:
            BertModel.__init__ = original_bert_init
            build_gdino_mmdet.GroundingDINO = original_detector_constructor
        extra = torch.load(checkpoint/'attn_weight.pt', map_location='cpu')
        overridden = []
        for name, param in model.named_parameters():
            if 'gamma_' in name or 'text_choose_attn' in name:
                key = name.replace('model.visual_model.', 'base_model.model.model.visual_model.')
                value = extra[key]
                if value.shape != param.shape: raise ValueError(f'Attention shape mismatch: {name}')
                param.data.copy_(value)
                overridden.append(name)
        # Only official attn_weight.pt overrides may fill a missing checkpoint key.
        bad = dict(loading)
        legacy_gamma_aliases = {k.replace('gamma','weight') for k in overridden if 'gamma_' in k}
        bad['unexpected_keys'] = [k for k in loading.get('unexpected_keys',[]) if k not in legacy_gamma_aliases]
        bad['missing_keys'] = [k for k in loading.get('missing_keys',[]) if k not in overridden]
        if any(bad.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError(f'Incomplete official checkpoint load: {bad}')
        print(f'[Lenna] Validated {len(overridden)} official attention overrides',flush=True)
        del extra
        model.config.eos_token_id = self.tokenizer.eos_token_id
        model.config.bos_token_id = self.tokenizer.bos_token_id
        model.config.pad_token_id = self.tokenizer.pad_token_id
        print('[Lenna] Loading official CLIP-L/14 visual encoder',flush=True)
        model.get_model().initialize_vision_modules(model.get_model().config)
        model.get_model().get_vision_tower().to(dtype=torch.float32)
        self.model = model.float().to(self.device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(config.vision_tower,local_files_only=True)
        self.loading = dict(checkpoint=loading, official_attention_overrides=overridden,
            accounted_transformers_gamma_rename=sorted(set(loading.get('unexpected_keys',[])) & legacy_gamma_aliases))
        print(f'[Lenna] Ready on {self.device}, dtype={model.dtype}',flush=True)
        self.last_response = None
        official_generate = model.generate
        def checked_generate(*args, **kwargs):
            outputs = official_generate(*args, **kwargs)
            self.last_response = self.tokenizer.decode(outputs.sequences[0][outputs.sequences[0] != -200],skip_special_tokens=False)
            n = int((outputs.sequences[0] == self.det_id).sum())
            if n != 1: raise DetectionTokenError(f'Official detection branch requires one [DET]; generated {n}')
            return outputs
        model.generate = checked_generate

    def __call__(self, path, phrase):
        from model.llava import conversation as conversation_lib
        from model.llava.mm_utils import tokenizer_image_token
        from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN
        from utils.create_test_annfile_mmdet import load_as_mmdet
        conv = conversation_lib.conv_templates['llava_v1'].copy(); conv.messages=[]
        prompt = DEFAULT_IMAGE_TOKEN+'\n'+f'Please detect the {phrase} in this image.'
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN+DEFAULT_IMAGE_TOKEN+DEFAULT_IM_END_TOKEN)
        conv.append_message(conv.roles[0],prompt); conv.append_message(conv.roles[1],'')
        prompt = conv.get_prompt()
        image = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        h,w = image.shape[:2]
        clip = self.processor.preprocess(image,return_tensors='pt')['pixel_values'].to(self.device).float()
        dino = load_as_mmdet(str(path),caption=phrase)
        ids = tokenizer_image_token(prompt,self.tokenizer,return_tensors='pt').unsqueeze(0).to(self.device)
        self.last_response = None
        try:
            with torch.inference_mode():
                _, outputs = self.model.evaluate(clip,dino,ids,None,[(h,w)],max_new_tokens=512,
                    tokenizer=self.tokenizer,caption=[prompt])
        except DetectionTokenError as exc:
            return dict(pred_xyxy=None,parse_error=str(exc),candidate_boxes=[],candidate_scores=[],
                prompt=prompt,response=self.last_response,clip_shape=list(clip.shape),detector_shape=list(dino['inputs'].shape))
        boxes = outputs[0].pred_instances.bboxes.detach().float().cpu().tolist()
        scores = outputs[0].pred_instances.scores.detach().float().cpu().tolist()
        selected = max(range(len(scores)),key=scores.__getitem__) if scores else None
        box = boxes[selected] if selected is not None else None
        error = None
        if box is None: error='no_candidates'
        elif len(box)!=4 or not all(math.isfinite(x) for x in box) or not(0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):
            box=None; error='invalid_native_box'
        return dict(pred_xyxy=box,parse_error=error,candidate_boxes=boxes,candidate_scores=scores,
            selected_index=selected,prompt=prompt,response=self.last_response,clip_shape=list(clip.shape),
            detector_shape=list(dino['inputs'].shape),detector_scale=dino['data_samples'].scale_factor)
