"""Text mode v2: a frozen pretrained language model + a small head trained by tools/train_text.py on RAID
(11 LLMs, 8 domains, OCR-noise augmented). Why: the app's v1 model (Hello-SimpleAI/chatgpt-detector-roberta) was
trained on HC3 only (Dec 2022 ChatGPT answers). Training and the app share normalise() and embed(), so OCR text is
treated identically. Which encoder is used is stored in models/text_head.pt (chosen on dev data)."""
import os
import re
import unicodedata

import torch

from feedback import load_head
from scoring import MIN_WORDS
from voice_ssl import Head, device  # same head design as voice mode: layer weights + small MLP

# name -> (HF id, pinned commit, licence). Local copies in models/<name>/ (git-ignored, ~1-1.4 GB each).
ENCODERS = {"roberta-large": ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59", "MIT"),
            "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "Apache-2.0")}
LAYER_STEP = 2  # keep every 2nd hidden state: halves feature storage, the head still sees early/mid/late layers
MAX_TOKENS = 512
MODELS = os.path.join(os.path.dirname(__file__), "models")
HEAD = os.path.join(MODELS, "text_head.pt")
_enc, _head = {}, None
last = None  # features scored last, for 'Wrong?' feedback (feedback.take); memory only
_use_slim = True  # models/<name>-slim (tools/slim_models.py): float16, same scores on GPU


def normalise(text):
    """Undo what OCR adds: hyphenated line breaks, line wrapping, odd spacing, zero-width characters."""
    text = unicodedata.normalize("NFKC", text).replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"(\w)-[ \t]*\r?\n\s*(\w)", r"\1\2", text)  # "exam-\nple" -> "example"
    return " ".join(text.split())


def fetch_encoder(name):
    local = os.path.join(MODELS, name)
    if not os.path.exists(os.path.join(local, "config.json")):
        from huggingface_hub import snapshot_download

        mid, rev, _ = ENCODERS[name]
        snapshot_download(mid, revision=rev, local_dir=local, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    return local


def encoder(name):
    if name not in _enc:
        from transformers import AutoModel, AutoTokenizer

        slim = os.path.join(MODELS, name + "-slim")
        path = slim if _use_slim and os.path.exists(os.path.join(slim, "config.json")) else fetch_encoder(name)
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = torch.float16 if device() == "cuda" else torch.float32
        _enc[name] = tok, AutoModel.from_pretrained(path, dtype=dtype).eval().to(device())
    return _enc[name]


@torch.no_grad()
def embed(texts, name):
    """texts -> (n, layers, dim) float16: attention-masked mean of every LAYER_STEP-th hidden state."""
    tok, enc = encoder(name)
    b = tok([normalise(t) for t in texts], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(device())
    hs = enc(**b, output_hidden_states=True).hidden_states[::LAYER_STEP]
    m = b["attention_mask"].unsqueeze(-1).float()
    f = torch.stack([(h.float() * m).sum(1) / m.sum(1) for h in hs], 1)
    return torch.nan_to_num(f, nan=0.0, posinf=6e4, neginf=-6e4).clamp(-6e4, 6e4).half().cpu()  # fp16 overflow (Qwen) -> finite


def head():
    global _head
    if _head is None:
        ck = load_head(HEAD)  # a refitted head from 'Wrong?' feedback if valid, else shipped
        h = Head(**ck["config"])
        h.load_state_dict(ck["state"])
        _head = h.eval(), ck["encoder_name"]
    return _head


def available():
    """True when the trained head and its encoder are on disk (the app then uses this instead of v1)."""
    return os.path.exists(HEAD)  # the encoder is fetched on first use, like voice_ssl / frame_ssl


def score_text(text):
    """P(AI) for OCR'd text; None when under MIN_WORDS words (too short to judge)."""
    if len(normalise(text).split()) < MIN_WORDS:
        return None
    global last
    h, name = head()
    f = embed([text], name)
    last = f[0]
    with torch.no_grad():
        return float(torch.sigmoid(h(f)))
