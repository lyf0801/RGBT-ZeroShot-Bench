"""Compare REC adapter against executable snippets from pinned author code."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer
from llmdet_rec_runtime import ROOT, official_helpers, select_rec, resize_official
from PIL import Image


def main():
    helpers = official_helpers()
    detector = (ROOT/'vendor/LLMDet/mmdet/models/detectors/grounding_dino.py').read_text()
    head = (ROOT/'vendor/LLMDet/mmdet/models/dense_heads/grounding_dino_head.py').read_text()
    node = next(n for n in ast.parse(head).body if isinstance(n, ast.FunctionDef)
                and n.name == 'convert_grounding_to_cls_scores')
    namespace = dict(torch=torch, Tensor=torch.Tensor, List=list)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<official scorer>', 'exec'), namespace)
    # Execute exact author direction block; do not restate it in the test.
    start = detector.index('                    H, W = data_sample.ori_shape', detector.index('if is_rec_task:', detector.index('def predict(')))
    end = detector.index('            data_sample.pred_instances = pred_instances', start)
    import textwrap
    direction_code = compile(textwrap.dedent(detector[start:end]), '<official spatial ranking>', 'exec')
    torch.manual_seed(2026)
    logits = torch.randn(900, 256)
    boxes = torch.rand(900, 4)
    mapping = {1: [2, 3], 2: [7, 8]}
    checks = []
    for caption in ['the man', 'the left man', 'right top person', 'upper left', 'under bottom right']:
        cls = namespace['convert_grounding_to_cls_scores'](logits.sigmoid()[None], [mapping])[0]
        scores, inds = cls.flatten().topk(30)
        ids = inds // len(mapping)
        cb = boxes[ids]
        xyxy = torch.cat((cb[:, :2]-cb[:, 2:]/2, cb[:, :2]+cb[:, 2:]/2), -1).clamp(0, 1)
        xyxy *= xyxy.new_tensor([1280, 720, 1280, 720])
        instance = SimpleNamespace(scores=scores, bboxes=xyxy)
        scope = dict(torch=torch, data_sample=SimpleNamespace(ori_shape=(720,1280), text=caption), pred_instances=instance)
        exec(direction_code, scope)
        got = select_rec(logits, boxes, mapping, 1280, 720, caption)
        torch.testing.assert_close(torch.tensor(got['candidate_boxes']), instance.bboxes, rtol=0, atol=0)
        torch.testing.assert_close(torch.tensor(got['candidate_scores']), instance.scores, rtol=0, atol=0)
        assert got['candidate_query_ids'] == ids[scope['inds']].tolist()
        checks.append(caption)
    # Regression: a very confident object-token cannot outrank the subject.
    p = torch.full((900, 256), .001)
    p[0, 2:4] = .65; p[0, 9] = .99; p[1, 2:4] = .85
    got = select_rec(torch.logit(p), boxes, {1:[2,3]}, 1280,720,'man with umbrella')
    assert int(p.max(-1).values.argmax()) == 0 and got['candidate_query_ids'][0] == 1
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT/'checkpoints/llmdet_large'), local_files_only=True)
    subjects = {}
    for caption in ['the man with an umbrella. ', 'the car on the left. ', 'red vehicle.', 'a person behind the truck. ']:
        spans, entities = helpers['get_rec_phrase'](caption)
        tokenized = tokenizer([caption], return_tensors='pt')
        positive = helpers['create_positive_map'](tokenized, spans, 256)
        mapping = helpers['create_positive_map_label_to_token'](positive, plus=1)
        assert all(mapping.values())
        subjects[caption] = dict(entities=entities, spans=spans, tokens=mapping)
    for size in [(1280,720),(640,512),(480,640)]:
        image=Image.new('RGB',size)
        scale=min(1333/max(size),800/min(size))
        assert resize_official(image).size == tuple(int(x*scale+.5) for x in size)
    result = dict(status='passed', official_direction_cases=checks,
                  exact_float32_candidate_parity=True, global_max_regression=True, subjects=subjects)
    out=ROOT/'runs/llmdet_unit_verification.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
