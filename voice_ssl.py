"""Voice mode v2: frozen wav2vec2 XLS-R 300M encoder + a small head trained by tools/train_voice.py.
Why: AASIST (ASVspoof 2019 studio audio) rated a real TED talk 92-100% AI. Self-supervised speech encoders trained on
~436k hours of varied speech transfer far better to real-world audio; only the small head is trained here.
Training and the app share embed(), so preprocessing (16 kHz, loudness normalisation, 4 s windows) is identical."""
import os

import numpy as np
import torch

from feedback import load_head

ENCODER, REVISION = "facebook/wav2vec2-xls-r-300m", "1a640f32ac3e39899438a2931f9924c02f080a54"  # Apache-2.0
SR, WIN = 16000, 64000  # 4 s windows
TARGET_RMS = 0.05  # loudness normalisation: the score must not depend on playback volume
MODELS = os.path.join(os.path.dirname(__file__), "models")
HEAD = os.path.join(MODELS, "voice_head.pt")  # small, in git
LOCAL = FULL = os.path.join(MODELS, "wav2vec2-xls-r-300m")  # 1.2 GB, git-ignored; fetched by fetch_encoder()
_enc = None
_use_slim = True  # models/<name>-slim (tools/slim_models.py): float16, only the weights used; same scores on GPU


def model_path():
    slim = FULL + "-slim"
    return slim if _use_slim and os.path.exists(os.path.join(slim, "config.json")) else fetch_encoder()




def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def encoder():
    global _enc
    if _enc is None:
        from transformers import Wav2Vec2Model

        dtype = torch.float16 if device() == "cuda" else torch.float32
        _enc = Wav2Vec2Model.from_pretrained(model_path(), dtype=dtype).eval().to(device())
        if device() == "cuda":
            _enc = _enc.half()
    return _enc


def fetch_encoder():
    """Download the pinned encoder into the project folder once (not the user's HF cache), return its path."""
    if not os.path.exists(os.path.join(LOCAL, "config.json")):
        from huggingface_hub import snapshot_download

        snapshot_download(ENCODER, revision=REVISION, local_dir=LOCAL, allow_patterns=["*.json", "*.bin"])
    return LOCAL


def normalise(x):
    x = np.asarray(x, np.float32)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x ** 2)))
    return x * (TARGET_RMS / rms) if rms > 1e-5 else x


def windows(x, max_windows=None):
    """4 s windows (a short clip is repeated to fill one, as AASIST does); a tail under 2 s is dropped."""
    if len(x) == 0:
        return []
    if len(x) < WIN:
        return [np.tile(x, int(np.ceil(WIN / len(x))))[:WIN]]
    n = len(x) // WIN + (len(x) % WIN >= WIN // 2)
    out = [x[i * WIN:(i + 1) * WIN] if (i + 1) * WIN <= len(x) else np.tile(x[i * WIN:], 2)[:WIN] for i in range(n)]
    return out[:max_windows] if max_windows else out


@torch.no_grad()
def embed(clips):
    """clips: list of 16 kHz float arrays, one 4 s window each -> (n, layers, 1024) float16 mean-pooled hidden states."""
    enc = encoder()
    x = torch.from_numpy(np.stack([normalise(c) for c in clips])).to(device())
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)  # XLS-R's own input normalisation
    hs = enc(x.to(enc.dtype), output_hidden_states=True).hidden_states  # 25 x (n, frames, 1024)
    return torch.stack([h.mean(1) for h in hs], 1).half().cpu()


class Head(torch.nn.Module):
    """Learned softmax weights over the encoder layers, then a small MLP. Output: logit of P(AI)."""

    def __init__(self, layers=25, dim=1024, hidden=256, drop=0.3):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(layers))
        self.mlp = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(drop), torch.nn.Linear(dim, hidden),
                                       torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(hidden, 1))

    def forward(self, f):  # f: (n, layers, dim)
        return self.mlp((torch.softmax(self.w, 0)[None, :, None] * f.float()).sum(1)).squeeze(1)


_head = last = None  # last: features scored last, for 'Wrong?' feedback (feedback.take); memory only


def head():
    global _head
    if _head is None:
        ck = load_head(HEAD)  # a refitted head from 'Wrong?' feedback if valid, else shipped
        _head = Head(**ck["config"])
        _head.load_state_dict(ck["state"])
        th = ck.get("threshold", 0.5)  # calibrated on real-speaker dev recordings: shift it to 0.5 so the app's bands apply
        _head.mlp[-1].bias.data -= float(np.log(th / (1 - th)))
        _head.eval()
    return _head


def score_voice(x, sr=SR, min_rms=1e-3):
    """P(AI) for a clip: mean over its 4 s windows. None when near-silent (nothing to judge)."""
    from voice import to_mono16k

    x = to_mono16k(x, sr)
    if len(x) == 0 or float(np.sqrt(np.mean(x ** 2))) < min_rms:
        return None
    global last
    f = embed(windows(x, max_windows=8))
    last = f.float().mean(0)  # shortcut: mean over the clip's windows stands for the clip
    with torch.no_grad():
        return float(torch.sigmoid(head()(f)).mean())
