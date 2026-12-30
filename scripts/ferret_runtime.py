"""Official Ferret REC preprocessing, prompting, decoding and coordinate conversion."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '25985c2c4f24b12bc917bd94ec8c879a89176644'


def parse_box(answer, width, height):
    match = re.search(r'\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]', answer)
    if match is None:
        return None
    x1, y1, x2, y2 = map(int, match.groups())
    if max(x1, y1, x2, y2) > 1000 or x2 <= x1 or y2 <= y1:
        return None
    # Official eval_refexp.py casts scaled coordinates to int.
    pred = [int(x1 * width / 1000), int(y1 * height / 1000),
            int(x2 * width / 1000), int(y2 * height / 1000)]
    return pred if pred[2] > pred[0] and pred[3] > pred[1] else None


class FerretRuntime:
    def __init__(self, model_path, device):
        import torch
        sys.path.insert(0, str(ROOT / 'vendor/Ferret'))
        from ferret.model.builder import load_pretrained_model
        from ferret.utils import disable_torch_init
        torch.cuda.set_device(torch.device(device))
        disable_torch_init()
        self.tokenizer, self.model, self.processor, self.context_len = load_pretrained_model(
            str(model_path.resolve()), None, 'ferret-13b', device_map={'': device})
        self.model.eval()
        self.device = device

    def __call__(self, image, phrase, index):
        import torch
        from ferret.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        from ferret.conversation import conv_templates, SeparatorStyle
        from ferret.mm_utils import tokenizer_image_token, KeywordsStoppingCriteria
        question = 'What is the location of ' + phrase.replace(',', '').strip() + ' in the image?'
        image_token = (DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                       if self.model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN)
        conv = conv_templates['ferret_v1'].copy()
        conv.append_message(conv.roles[0], image_token + '\n' + question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)
        pixels = self.processor.preprocess(image, return_tensors='pt', do_resize=True,
            do_center_crop=False, size=[336, 336])['pixel_values'].half().to(self.device)
        stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping = KeywordsStoppingCriteria([stop], self.tokenizer, ids)
        # Retain official sampling (temperature .001), reproducible across restarts.
        torch.manual_seed(index)
        with torch.inference_mode():
            generated = self.model.generate(ids, images=pixels, do_sample=True, temperature=0.001,
                top_p=None, num_beams=1, max_new_tokens=1024, use_cache=True, stopping_criteria=[stopping])
        answer = self.tokenizer.batch_decode(generated[:, ids.shape[1]:], skip_special_tokens=True)[0].strip()
        if answer.endswith(stop):
            answer = answer[:-len(stop)].strip()
        return answer, prompt
