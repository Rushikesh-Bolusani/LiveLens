"""Video frames v2: frozen CLIP ViT-L/14 image encoder + a small head trained by tools/train_video.py (the UnivFD
recipe, Ojha et al. CVPR 2023: CLIP features generalise across generators far better than a fine-tuned CNN).
CLIP weights: openai/clip-vit-large-patch14 (MIT, github.com/openai/CLIP; the HF card states no licence field)."""
import io
import os

import numpy as np
import torch
from PIL import Image

from feedback import load_head

ENCODER, REVISION = "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41"
MODELS = os.path.join(os.path.dirname(__file__), "models")
HEAD = os.path.join(MODELS, "frame_head.pt")  # small, in git
LOCAL = FULL = os.path.join(MODELS, "clip-vit-large-patch14")  # 1.7 GB, git-ignored
_enc = _proc = _head = None
last = None  # features the head scored last, for an opt-in 'Wrong?' correction (feedback.take); memory only
_use_slim = True  # models/<name>-slim (tools/slim_models.py): float16, only the weights used; same scores on GPU


def model_path():
    slim = FULL + "-slim"
    return slim if _use_slim and os.path.exists(os.path.join(slim, "config.json")) else fetch_encoder()




def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def fetch_encoder():
    if not os.path.exists(os.path.join(LOCAL, "config.json")):
        from huggingface_hub import snapshot_download

        snapshot_download(ENCODER, revision=REVISION, local_dir=LOCAL,
                          allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
    return LOCAL


def encoder():
    global _enc, _proc
    if _enc is None:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        path = model_path()
        _proc = CLIPImageProcessor.from_pretrained(path)
        dtype = torch.float16 if device() == "cuda" else torch.float32
        _enc = CLIPVisionModelWithProjection.from_pretrained(path, dtype=dtype).eval().to(device())
        if device() == "cuda":
            _enc = _enc.half()
    return _enc, _proc


def screen_like(img, side=480, quality=70):
    """What a frame looks like after playback + screen capture: downscaled, then JPEG-compressed."""
    img = img.convert("RGB")
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


@torch.no_grad()
def embed(images):
    """PIL images -> (n, 768) float16 CLIP image embeddings (centre crop 224, CLIP's own normalisation)."""
    enc, proc = encoder()
    px = proc(images=[i.convert("RGB") for i in images], return_tensors="pt")["pixel_values"].to(device(), enc.dtype)
    return enc(pixel_values=px).image_embeds.half().cpu()


class Head(torch.nn.Module):
    def __init__(self, dim=768, hidden=256, drop=0.3):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(drop), torch.nn.Linear(dim, hidden),
                                       torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden, 1))

    def forward(self, f):
        return self.mlp(f.float()).squeeze(1)


def head():
    global _head
    if _head is None:
        ck = load_head(HEAD)  # a refitted head from 'Wrong?' feedback if valid, else shipped
        _head = Head(**ck["config"])
        _head.load_state_dict(ck["state"])
        _head.eval()
    return _head


def available():
    return os.path.exists(HEAD)


def score_frame(img):
    """P(AI) for one video frame (PIL image): mean over the two views the head was trained on (as captured, and
    screen-compressed). Single views of real stage footage swung 0.2-0.95, the mean is steadier."""
    global last
    f = embed([img, screen_like(img, 480, 75)])
    last = f.float().mean(0)  # shortcut: mean of the two views' features stands for the frame
    with torch.no_grad():
        return float(torch.sigmoid(head()(f)).mean())
