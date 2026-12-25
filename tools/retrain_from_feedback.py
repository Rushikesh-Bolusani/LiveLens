"""Refit a mode's head on the user's own "Wrong?" corrections (%LOCALAPPDATA%\\LiveLens\\feedback.jsonl, see feedback.py).
Starts from the shipped head (models/*_head.pt) with a small learning rate and writes %LOCALAPPDATA%\\LiveLens\\heads\\
only when the refitted head is no worse than the shipped one on the locked dev features of tools/train_<mode>.py
(EER no higher and AUC no lower, metrics.py). Dev, not test: this is a model choice, and test stays untouched.
Trains only on the user's labels, never on the model's own verdicts; refuses with fewer than MIN corrections.
Run: python tools/retrain_from_feedback.py [text|image|voice|video ...]   (default: every mode)"""
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import feedback  # noqa: E402
from metrics import auc, eer  # noqa: E402

MIN = 20
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
HEADS = {"text": "text_head.pt", "image": "image_head.pt", "voice": "voice_head.pt", "video": "frame_head.pt"}


def corrections(mode, path=None):
    """The user's corrections for a mode -> list of (features array, label). p (the model's verdict) is never used."""
    path = path or feedback.feedback_path()
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("mode") == mode and r.get("label") in (0, 1) and r.get("feat") is not None:
            out.append((np.asarray(r["feat"], np.float32), int(r["label"])))
    return out


def build(mode, ck):
    import frame_ssl
    import voice_ssl

    h = (voice_ssl.Head if mode in ("text", "voice") else frame_ssl.Head)(**ck["config"])  # text_ssl reuses voice's Head
    h.load_state_dict(ck["state"])
    return h.eval()


@torch.no_grad()
def predict(h, X):
    h.eval()
    return np.concatenate([torch.sigmoid(h(torch.from_numpy(np.asarray(c, np.float32)))).numpy()
                           for c in np.array_split(X, max(1, len(X) // 512))])


def refit(h, X, y, epochs=30, lr=1e-4, wd=1e-2, seed=0):
    """Fine-tune a copy of h on the corrections (class-balanced BCE); small lr so it nudges, not replaces, the head."""
    torch.manual_seed(seed)
    h = copy.deepcopy(h).train()
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    pos_w = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt)).split(16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(h(Xt[idx]), yt[idx], pos_weight=pos_w)
            opt.zero_grad(), loss.backward(), opt.step()
    return h.eval()


def dev_set(mode, ck):
    """Locked dev features and labels of a mode, the same rows tools/train_<mode>.py chose its shipped head on."""
    if mode == "voice":
        # shortcut: the ordinary dev split only; the real-chain loopback dev set needs the encoder to re-embed audio
        from tools.train_voice import FEAT, META, split_of

        meta = json.load(open(META))
        dv = np.array([split_of(m["ds"] + ":" + m["group"]) == "dev" for m in meta])
        return np.asarray(np.load(FEAT, mmap_mode="r")[dv], np.float32), np.array([m["y"] for m in meta])[dv]
    if mode == "text":
        from tools.train_text import feat_path, load_items

        items = load_items()
        dv = np.array([it.get("ds") == "raid" and it.get("split") == "dev" and it.get("cond") in ("clean", "ocrsim")
                       for it in items])
        X = np.load(feat_path(ck["encoder_name"]), mmap_mode="r")[dv]
        return np.nan_to_num(np.asarray(X, np.float32), nan=0.0, posinf=6e4, neginf=-6e4), np.array([int(it["y"]) for it in items])[dv]
    if mode == "image":
        from tools.train_image import chunks
        from tools.train_voice import split_of

        X, y = [], []
        for f in chunks("clip", "of_train"):  # dev = prompt groups of the OpenFake train pool, screen view (what the app sees)
            meta = json.load(open(f))
            k = np.array([m["view"] == "screen" and split_of("of:" + m["group"], test=0.0, dev=0.15) == "dev" for m in meta])
            X.append(np.load(f[:-5] + ".npy")[k]), y.append(np.array([m["y"] for m in meta])[k])
        return np.concatenate(X).astype(np.float32), np.concatenate(y)
    from tools.train_video import FEAT, GB_FEAT, GB_META, META, NEW_FEAT, NEW_META
    from tools.train_voice import split_of

    X, meta = [np.load(FEAT)], [dict(m, subset="genvideo") for m in json.load(open(META))]
    for fp, mp in ((GB_FEAT, GB_META), (NEW_FEAT, NEW_META)):
        if os.path.exists(fp):
            X.append(np.load(fp)), meta.extend(json.load(open(mp)))
    sp = np.array([m.get("split") if m["subset"] in ("rapidata", "aigvd") else "ood" if m["subset"] in ("ood", "wild")
                   else split_of("genvideo:" + m["vid"]) for m in meta])  # the split logic of train_video.main_train
    dv = sp == "dev"
    return np.concatenate(X)[dv].astype(np.float32), np.array([m["y"] for m in meta])[dv]


def retrain(mode, fb_path=None, dev=None, out_dir=None, fit=refit):
    """Returns True (new head written), False (kept the shipped head) or None (refused: too few corrections)."""
    rows = corrections(mode, fb_path)
    if len(rows) < MIN:
        print(f"{mode}: {len(rows)} corrections, need at least {MIN}; nothing done.")
        return None
    shipped = os.path.join(MODELS, HEADS[mode])
    ck = torch.load(shipped, map_location="cpu")
    Xd, yd = dev if dev is not None else dev_set(mode, ck)
    rows = [(f, l) for f, l in rows if f.shape == Xd.shape[1:]]  # lines from another encoder (an older head) don't fit
    if len(rows) < MIN:
        print(f"{mode}: only {len(rows)} corrections match this head's features, need at least {MIN}; nothing done.")
        return None
    X, y = np.stack([f for f, _ in rows]), np.array([l for _, l in rows])
    old = build(mode, ck)
    new = fit(old, X, y)
    so, sn = predict(old, Xd), predict(new, Xd)
    (oe, oa), (ne, na) = (eer(yd, so), auc(yd, so)), (eer(yd, sn), auc(yd, sn))
    print(f"{mode}: refit on {len(y)} corrections ({int(y.sum())} AI-made, {int((y == 0).sum())} made by a person); "
          f"locked dev set n={len(yd)}: EER {oe:.2%} -> {ne:.2%}, AUC {oa:.4f} -> {na:.4f}")
    if ne > oe or na < oa:
        print(f"{mode}: the refitted head is worse on the dev set; kept the shipped head, nothing written.")
        return False
    out = os.path.join(out_dir or os.path.join(feedback.home(), "heads"), HEADS[mode])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(dict(ck, state=new.state_dict(), feedback=len(y), dev_eer=ne, dev_auc=na), out)
    print(f"{mode}: wrote {out} (the app uses it from the next start).")
    return True


if __name__ == "__main__":
    for m in sys.argv[1:] or list(HEADS):
        retrain(m)
