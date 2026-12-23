"""Shrink the three encoders on disk without changing what the app computes.

On a GPU the app already runs every encoder in float16 (frame_ssl / voice_ssl / text_ssl call .half()), so storing the
weights as float16 gives the same numbers. CLIP is saved vision-only (the app never loads its text tower).
Writes models/<name>-slim/ next to the originals; the loaders prefer a -slim folder when it exists.
`python tools/slim_models.py` then `python tools/slim_models.py --verify` (scores before vs after, same inputs).
"""
import glob
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import torch  # noqa: E402

import frame_ssl  # noqa: E402
import text_ssl  # noqa: E402
import voice_ssl  # noqa: E402

FULL = {"clip": frame_ssl.FULL, "wav2vec2": voice_ssl.FULL, "roberta": os.path.join(text_ssl.MODELS, "roberta-large")}


def slim():
    from transformers import AutoModel, CLIPVisionModelWithProjection, Wav2Vec2Model

    for key, cls, extra in (("clip", CLIPVisionModelWithProjection, ["preprocessor_config.json"]),
                            ("wav2vec2", Wav2Vec2Model, ["preprocessor_config.json"]),
                            ("roberta", AutoModel, ["merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"])):
        src, dst = FULL[key], FULL[key] + "-slim"
        m = cls.from_pretrained(src, dtype=torch.float32).half()
        m.save_pretrained(dst, safe_serialization=True)
        for f in extra:
            if os.path.exists(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), dst)
        mb = sum(os.path.getsize(p) for p in glob.glob(os.path.join(dst, "*"))) / 1e6
        print(f"{key}: {dst} {mb:.0f} MB", flush=True)


def verify(n_img=64, n_aud=32):
    """Same inputs through the full and the slim encoder + shipped head: largest score change and verdict flips."""
    import json
    import random

    import numpy as np
    import soundfile as sf
    from PIL import Image

    from tools.train_video import early_frames

    td = r"D:\Downloads\LiveLens_app_v2\train_data"
    rng = random.Random(3)
    vids = sorted(glob.glob(os.path.join(td, "rapidata", "pool", "*.mp4")) + glob.glob(os.path.join(td, "aigvd_real", "*.mp4")))
    imgs = [f for v in rng.sample(vids, min(len(vids), n_img // 2)) for f in early_frames(v, n=2)][:n_img]
    imgs += [frame_ssl.screen_like(i, side=480, quality=70) for i in imgs[: n_img // 2]]
    wavs = sorted(glob.glob(os.path.join(td, "loopback_test2_clean_noenh", "*.wav")))
    clips = []
    for p in rng.sample(wavs, min(len(wavs), n_aud)):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        clips.append((x[: 4 * sr, 0], sr))
    items = [m for m in map(json.loads, open(os.path.join(td, "text", "items.jsonl"), encoding="utf-8")) if m["split"] == "test"]
    texts = [m["text"] for m in rng.sample(items, min(len(items), 64))]

    def run(use_slim):
        frame_ssl._use_slim = voice_ssl._use_slim = text_ssl._use_slim = use_slim
        frame_ssl._enc = frame_ssl._proc = voice_ssl._enc = None
        text_ssl._enc.clear()
        torch.cuda.empty_cache()
        out = {"image": [frame_ssl.score_frame(i) for i in imgs], "voice": [voice_ssl.score_voice(*c) for c in clips]}
        if texts:
            out["text"] = [text_ssl.score_text(t) for t in texts]
        return out

    a, b = run(False), run(True)
    ok = True
    for k in a:
        x = np.array([v if v is not None else np.nan for v in a[k]], float)
        y = np.array([v if v is not None else np.nan for v in b[k]], float)
        m = ~np.isnan(x)
        flips = int(((x[m] > 0.5) != (y[m] > 0.5)).sum())
        print(f"{k}: n={m.sum()} max |change| {np.abs(x[m] - y[m]).max():.2e}  verdict flips {flips}", flush=True)
        ok &= flips == 0
    print("SAME VERDICTS" if ok else "VERDICTS CHANGED", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    verify() if "--verify" in sys.argv else slim()
