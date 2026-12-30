"""RGB-T adaptation of OpenMMLab GLIP, retaining its pretrained grounding head."""
import copy
import hashlib
import json
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from mmengine.dist import get_rank
from mmengine.logging import MMLogger
from mmdet.models.detectors.glip import GLIP
from mmdet.registry import MODELS


def prepare_checkpoint(model, checkpoint, allowed_missing_prefixes=()):
    """Strictly audit single/dual-stream weights before modifying any parameter.

    Only the two nonpersistent HuggingFace embedding index buffers may be
    omitted by default. A new architecture may explicitly allow its own
    freshly initialized module prefix, but every pretrained key remains strict.
    """
    raw = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    if not isinstance(raw, dict) or not raw:
        raise ValueError('Checkpoint has no nonempty model state dictionary')
    state = OrderedDict()
    for key, value in raw.items():
        key = key[7:] if key.startswith('module.') else key
        if key in state:
            raise ValueError('Duplicate normalized checkpoint key: ' + key)
        state[key] = value
    source_keys = set(state)
    dual = any(k.startswith(('backbone_ir.', 'neck_ir.')) for k in state)
    copied = []
    if not dual:
        for key, value in list(state.items()):
            for source, target in [('backbone.', 'backbone_ir.'),
                                   ('neck.', 'neck_ir.')]:
                if key.startswith(source):
                    dest = target + key[len(source):]
                    state[dest] = value
                    copied.append(dest)
    expected = model.state_dict()
    scalar_reshapes = []
    # Older MMCV serialized Scale as shape [1]; current MMCV uses a scalar.
    # These five known one-element parameters are mathematically identical.
    for i in range(5):
        key = f'bbox_head.head.scales.{i}.scale'
        if (key in state and key in expected and torch.is_tensor(state[key])
                and state[key].numel() == expected[key].numel() == 1
                and state[key].shape != expected[key].shape):
            state[key] = state[key].reshape_as(expected[key])
            scalar_reshapes.append(key)
    ignored = []
    for key in list(state):
        if key not in expected and key.endswith(
                ('.embeddings.position_ids', '.embeddings.token_type_ids')):
            ignored.append(key)
            del state[key]
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = {key: {'checkpoint': list(getattr(state[key], 'shape', [])),
                        'model': list(expected[key].shape)}
                  for key in set(expected).intersection(state)
                  if not torch.is_tensor(state[key]) or
                  state[key].shape != expected[key].shape}
    initialized = [key for key in missing if key.startswith(allowed_missing_prefixes)]
    missing_pretrained = sorted(set(missing) - set(initialized))
    if missing_pretrained or unexpected or mismatched:
        raise RuntimeError('GLIP checkpoint audit FAILED:\n' + json.dumps(
            dict(missing=missing_pretrained, unexpected=unexpected,
                 shape_mismatch=mismatched), indent=2))
    parameters = dict(model.named_parameters())
    groups = Counter(key.split('.')[0] for key in state)
    report = dict(
        source_kind='dual_rgbt' if dual else 'single_rgb_glip',
        source_state_keys=len(source_keys), loaded_state_keys=len(state),
        copied_ir_state_keys=len(copied), loaded_parameter_tensors=len(parameters),
        loaded_parameter_numel=sum(p.numel() for p in parameters.values()),
        state_keys_by_module=dict(sorted(groups.items())), missing=[],
        unexpected=[], shape_mismatch={},
        ignored_nonpersistent_buffers=ignored,
        initialized_new_module_keys=initialized)
    report['equivalent_scalar_reshapes'] = scalar_reshapes
    return state, report


@MODELS.register_module()
class DualGLIP(GLIP):
    """Two independent visual towers, exact mean fusion, one native GLIP head.

    A sample's entire expression is one entity. This deliberately bypasses
    category-list splitting/NER, not the original GLIP losses or decoder.
    """

    def __init__(self, *args, pretrained=None, audit_path=None,
                 text_audit_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.backbone_ir = copy.deepcopy(self.backbone)
        self.neck_ir = copy.deepcopy(self.neck)
        self.pretrained = pretrained
        self.audit_path = audit_path
        self.checkpoint_audit = None
        self.text_audit_path = text_audit_path
        self._text_truncation_seen = set()

    def extract_feat(self, batch_inputs):
        if batch_inputs.ndim != 4 or batch_inputs.shape[1] != 6:
            raise ValueError('DualGLIP requires N x 6 x H x W: BGR followed by IR')
        rgb = self.neck(self.backbone(batch_inputs[:, :3]))
        thermal = self.neck_ir(self.backbone_ir(batch_inputs[:, 3:]))
        if len(rgb) != len(thermal):
            raise RuntimeError('RGB/IR feature pyramid levels differ')
        for r, t in zip(rgb, thermal):
            if r.shape != t.shape:
                raise RuntimeError('RGB/IR feature shapes differ')
        return tuple((r + t) * 0.5 for r, t in zip(rgb, thermal))

    def get_tokens_and_prompts(self, original_caption, custom_entities=False,
                              enhanced_text_prompts=None):
        if not isinstance(original_caption, str) or not original_caption.strip():
            raise ValueError('REC expects one nonempty expression string per sample')
        if enhanced_text_prompts is not None:
            raise ValueError('Prompt rewriting is not part of this REC baseline')
        caption = original_caption
        prompt = caption if caption.endswith('.') else caption + self._special_tokens
        tokenizer = self.language_model.tokenizer
        limit = self.language_model.max_tokens
        if limit != 256:
            raise ValueError('The pretrained GLIP REC head requires max_tokens=256')
        if not tokenizer.is_fast or tokenizer.truncation_side != 'right':
            raise ValueError('GLIP REC requires a fast tokenizer with right truncation')
        # Inspect the full tokenization only on CPU, suppressing HF's misleading
        # >512 warning. The full sequence is NEVER passed to the BERT encoder.
        options = dict(return_tensors='pt', return_offsets_mapping=True,
                       return_special_tokens_mask=True, verbose=False)
        tokenized = tokenizer([prompt], truncation=False, **options)
        full_length = tokenized.input_ids.shape[1]
        end = len(caption)
        if full_length > limit:
            tokenized = tokenizer([prompt], truncation=True,
                                  max_length=limit, **options)
            offsets = tokenized['offset_mapping'][0]
            content = ((tokenized['special_tokens_mask'][0] == 0)
                       & tokenized.attention_mask[0].bool()
                       & (offsets[:, 1] > offsets[:, 0])
                       & (offsets[:, 0] < len(caption)))
            if not content.any():
                raise ValueError('Truncation retained no expression text tokens')
            end = min(end, int(offsets[content, 1].max()))
            self._record_text_truncation(caption, full_length, tokenized, end)
        # Keep the original prompt: native BertModel.forward applies this SAME
        # prefix truncation, so model token IDs and positive-map IDs align even
        # when a truncation boundary lies inside a WordPiece-split word.
        return tokenized, prompt, [[[0, end]]], [caption]

    def _record_text_truncation(self, caption, full_length, tokenized, end):
        fingerprint = hashlib.sha256(caption.encode('utf-8')).hexdigest()
        if fingerprint in self._text_truncation_seen:
            return
        rank = get_rank()
        record = dict(policy='right_prefix_including_special_tokens', rank=rank,
                      max_tokens=self.language_model.max_tokens,
                      expression_sha256=fingerprint, input_expression=caption,
                      original_token_count=int(full_length),
                      retained_token_count=int(tokenized.input_ids.shape[1]),
                      retained_text_token_count=int((
                          (tokenized['special_tokens_mask'][0] == 0)
                          & tokenized.attention_mask[0].bool()).sum()),
                      effective_char_end=end)
        path = self.text_audit_path
        if path is None and self.audit_path:
            path = Path(self.audit_path).parent / 'text_truncation.jsonl'
        if path is not None:
            path = Path(path)
            path = path.with_name(f'{path.stem}.rank{rank}{path.suffix or ".jsonl"}')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        MMLogger.get_current_instance().warning(
            f'GLIP REC text truncated: rank={rank} sha256={fingerprint} '
            f'tokens={full_length}->{tokenized.input_ids.shape[1]} '
            f'(including special tokens); original expression preserved; audit={path}')
        self._text_truncation_seen.add(fingerprint)

    def get_positive_map(self, tokenized, tokens_positive):
        # Resolve spans to retained, non-special tokens before calling the native
        # GLIP map builder. This also handles leading/trailing whitespace without
        # its limited char_to_token +/-2 character fallback.
        offsets = tokenized['offset_mapping'][0]
        content = ((tokenized['special_tokens_mask'][0] == 0)
                   & tokenized.attention_mask[0].bool()
                   & (offsets[:, 1] > offsets[:, 0]))
        retained_spans = []
        for spans in tokens_positive:
            resolved = []
            for begin, end in spans:
                matches = content & (offsets[:, 1] > begin) & (offsets[:, 0] < end)
                if matches.any():
                    selected = offsets[matches]
                    resolved.append([int(selected[0, 0]), int(selected[-1, 1])])
            retained_spans.append(resolved)
        mapping, positive = super().get_positive_map(tokenized, retained_spans)
        if (positive.sum(-1) == 0).any():
            raise ValueError('An expression has no valid positive text tokens')
        length = tokenized.input_ids.shape[1]
        if (positive[:, :length][:, ~content] != 0).any():
            raise RuntimeError('Special or padding token incorrectly marked positive')
        return mapping, positive

    def get_tokens_positive_and_prompts(self, original_caption,
                                       custom_entities=False,
                                       enhanced_text_prompt=None,
                                       tokens_positive=None):
        tokenized, prompt, spans, entities = self.get_tokens_and_prompts(
            original_caption, custom_entities, enhanced_text_prompt)
        original_spans = [[[0, len(original_caption)]]]
        if (tokens_positive is not None and tokens_positive != original_spans
                and tokens_positive != spans):
            raise ValueError('REC prediction must score the complete expression')
        mapping, positive = self.get_positive_map(tokenized, spans)
        return mapping, prompt, positive, entities

    def load_rgbt_checkpoint(self, path, write_audit=True):
        # Trusted official / locally trained checkpoint only (PyTorch pickle).
        checkpoint = torch.load(str(path), map_location='cpu')
        state, report = prepare_checkpoint(self, checkpoint)
        self.load_state_dict(state, strict=True)
        report['checkpoint'] = str(Path(path).resolve())
        # load_state_dict copies values; branches must NOT share parameter storage.
        if next(self.backbone.parameters()).data_ptr() == next(
                self.backbone_ir.parameters()).data_ptr():
            raise RuntimeError('RGB and IR towers accidentally share parameter storage')
        self.checkpoint_audit = report
        if get_rank() == 0:
            print('GLIP strict checkpoint audit: ' + json.dumps(report), flush=True)
            if write_audit and self.audit_path:
                dest = Path(self.audit_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        return report

    def init_weights(self):
        if self._is_init:
            return
        super().init_weights()
        if self.pretrained:
            self.load_rgbt_checkpoint(self.pretrained)
