"""Official JiuTian-LION FlanT5-XXL RGB grounding runtime."""
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "699a4cc57e98a338f23058ef4198de073cab181a"
WEIGHT_REVISION = "66a0242ebb14e0e0a74b359c17b55e620365d7fb"
T5_REVISION = "ae7c9136adc7555eeccc78cdd960dfd60fb346ce"


def parse_normalized_box(response, width, height):
    match = re.search(r"\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]", response)
    if match is None:
        return None
    try:
        values = [float(v) for v in match.groups()]
    except ValueError:
        return None
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values):
        return None
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1 * width, y1 * height, x2 * width, y2 * height]


class LionRuntime:
    def __init__(self, device="cuda:0", config_path=None, model_weights=None):
        import torch
        from omegaconf import OmegaConf

        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        sys.path.insert(0, str(ROOT / "vendor/JiuTian-LION"))
        from models.lion_t5 import LIONT5InstructAdapter
        from preprocessors.lion_preprocessors import ImageEvalProcessor

        class AuditedLION(LIONT5InstructAdapter):
            def load_checkpoint(self, filename):
                message = super().load_checkpoint(filename)
                # Official releases may omit frozen pretrained components, but
                # learned grounding/adaptation parameters must never stay random.
                learned = {name for name, parameter in self.named_parameters()
                           if parameter.requires_grad}
                missing_learned = sorted(learned.intersection(message.missing_keys))
                if missing_learned or message.unexpected_keys:
                    raise ValueError(dict(missing_learned=missing_learned,
                                          unexpected=message.unexpected_keys))
                self.checkpoint_load_audit = dict(missing_frozen=message.missing_keys,
                                                 missing_learned=missing_learned,
                                                 unexpected=message.unexpected_keys)
                print('LION learned-parameter checkpoint coverage passed', flush=True)
                return message

        config = OmegaConf.load(config_path or ROOT / "configs/lion_flant5xxl.yaml")
        if model_weights is not None:
            config.model.pretrained = str(model_weights)
        self.model = AuditedLION.from_config(config.model).to(self.device).eval()
        # RAM is lazily constructed upstream; initialize before eval so its
        # dropout/stochastic-depth layers are also in inference mode.
        self.model._init_ram()
        self.model.eval()
        self.model.requires_grad_(False)
        self.processor = ImageEvalProcessor(image_size=224)

    def __call__(self, image_path, phrase):
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(image).unsqueeze(0).to(self.device)
        prompt = f"In the image <image>, can you locate {phrase} and let me know its coordinates?"
        with torch.inference_mode():
            tags = self.model.generate_tags(image)
            result = self.model.generate({
                "image": pixel_values,
                "question": [prompt],
                "tags": tags,
                "category": "region_level",
            })
        answer = result[0] if result else ""
        return {
            "response": answer,
            "tags": tags,
            "pred_xyxy": parse_normalized_box(answer, image.width, image.height),
            "width": image.width,
            "height": image.height,
        }
