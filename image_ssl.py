"""Image mode v2: frozen CLIP ViT-L/14 image encoder (shared with frame_ssl.py) + a small head trained by
tools/train_image.py on OpenFake (CC BY-NC 4.0), every image also as a 'screen-captured' copy, since the app scores
screenshots. The UnivFD recipe (Ojha et al., CVPR 2023). See reports/image_training.md for the numbers."""
import os

import torch

import frame_ssl as F

HEAD = os.path.join(F.MODELS, "image_head.pt")  # small
_head = None


def matched(img):
    """Format-neutral copy (JPEG q90, max side 512): if only the original file format separated the classes, this
    view would show it."""
    return F.screen_like(img, side=512, quality=90)


def views(img, rng):
    """orig / matched / screen copies of one image; screen = random downscale + JPEG, like a screenshot of it."""
    img = img.convert("RGB")
    return {"orig": img, "matched": matched(img),
            "screen": F.screen_like(img, side=rng.choice([480, 720, 1024]), quality=rng.randint(55, 90))}


def head():
    global _head
    if _head is None:
        ck = torch.load(HEAD, map_location="cpu")
        _head = F.Head(**ck["config"])
        _head.load_state_dict(ck["state"])
        _head.eval()
    return _head


def available():
    return os.path.exists(HEAD)


def score_image(img):
    """P(AI) for one image (PIL)."""
    with torch.no_grad():
        return float(torch.sigmoid(head()(F.embed([img])))[0])
