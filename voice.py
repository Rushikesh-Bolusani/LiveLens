"""Voice mode: AASIST anti-spoofing (clovaai/aasist, MIT; weights trained on ASVspoof 2019 LA).
Score = P(AI) in 0..1. shortcut: P(AI) is the raw softmax, not calibrated; fit Platt/temperature scaling on dev data."""
import json
import os

import numpy as np
import torch

from third_party.aasist.AASIST import Model

HERE = os.path.join(os.path.dirname(__file__), "third_party", "aasist")
SR, NB_SAMP = 16000, 64600  # the model takes ~4.04 s at 16 kHz
# Architecture settings copied from the repo's config/AASIST-L.conf and AASIST.conf.
CONFIGS = {
    "AASIST-L": {"architecture": "AASIST", "nb_samp": NB_SAMP, "first_conv": 128, "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
                 "gat_dims": [24, 32], "pool_ratios": [0.4, 0.5, 0.7, 0.5], "temperatures": [2.0, 2.0, 100.0, 100.0]},
    "AASIST": {"architecture": "AASIST", "nb_samp": NB_SAMP, "first_conv": 128, "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
               "gat_dims": [64, 32], "pool_ratios": [0.5, 0.7, 0.5, 0.5], "temperatures": [2.0, 2.0, 100.0, 100.0]},
}
_model = {}


def load(name="AASIST-L"):
    if name not in _model:
        m = Model(CONFIGS[name])
        m.load_state_dict(torch.load(os.path.join(HERE, f"{name}.pth"), map_location="cpu"))
        _model[name] = m.eval()
    return _model[name]


def to_mono16k(x, sr):
    """x: float array (samples,) or (samples, channels)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import math

        import soxr  # what librosa.resample(res_type="soxr_hq") runs, without librosa's ~290 MB of dependencies

        y = soxr.resample(x, sr, SR, quality="soxr_hq")
        n = math.ceil(len(x) * SR / sr)  # librosa then pads / trims to this length; bit-identical (checked on 72 cases)
        x = np.pad(y, (0, max(0, n - len(y))))[:n]
    return x


def chunks(x):
    """Split into NB_SAMP pieces. A short clip is repeated to fill one chunk (the same padding the AASIST repo uses);
    a leftover tail under half a chunk is dropped."""
    if len(x) < NB_SAMP:
        return [np.tile(x, int(np.ceil(NB_SAMP / max(len(x), 1))))[:NB_SAMP]] if len(x) else []
    n = len(x) // NB_SAMP
    out = [x[i * NB_SAMP:(i + 1) * NB_SAMP] for i in range(n)]
    tail = x[n * NB_SAMP:]
    if len(tail) >= NB_SAMP // 2:
        out.append(np.tile(tail, 2)[:NB_SAMP])
    return out


def score_chunks(x, name="AASIST-L"):
    """Returns one P(AI) per chunk. Silence is scored too; the caller decides what to do with quiet audio."""
    cs = chunks(x)
    if not cs:
        return []
    with torch.no_grad():
        _, logits = load(name)(torch.from_numpy(np.stack(cs)))
    return torch.softmax(logits, dim=1)[:, 0].tolist()  # index 0 = spoof, index 1 = bona fide (repo's convention)


def score_voice(x, sr=SR, name="AASIST-L", min_rms=1e-3):
    """Clip score = mean of chunk scores. None when the audio is near-silent (nothing to judge)."""
    x = to_mono16k(x, sr)
    if len(x) == 0 or float(np.sqrt(np.mean(x ** 2))) < min_rms:
        return None
    s = score_chunks(x, name)
    return float(np.mean(s)) if s else None
