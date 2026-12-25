"""Train and test the voice head (voice_ssl.py) on real internet data.
Authorised by Rushi in chat on 2026-12-22 ("train, test from the internet"); this does not touch DATASET_APPROVED.txt.

Data (downloaded to D:\\Downloads\\LiveLens_app_v2\\train_data, not in git):
  itw  = SpeechAntiSpoofingBenchmarks/InTheWild (Apache-2.0): 31,779 clips, 58 public figures, real speeches + deepfakes
  gary = garystafford/deepfake-audio-detection (CC BY 4.0): 933 YouTube real + 933 modern TTS (ElevenLabs, Polly, ...)
Splits are group-disjoint: itw by speaker, gary by source video / TTS script, so no voice or recording is in two splits.

  python tools/train_voice.py extract   # once: encoder features -> features.npy + meta.json (GPU ~10 min)
  python tools/train_voice.py train     # head training, all experiments, report, saves models/voice_head.pt
"""
import glob
import hashlib
import io
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import voice_ssl as V  # noqa: E402
from metrics import auc, eer  # noqa: E402
from voice import to_mono16k  # noqa: E402

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data"
FEAT, META = os.path.join(ROOT, "features.npy"), os.path.join(ROOT, "meta.json")
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "voice_training.md")


def split_of(group, test=0.2, dev=0.1):
    """Deterministic group -> split, so the same speaker/video always lands in the same split."""
    h = int(hashlib.sha1(group.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "dev" if h < test + dev else "train"


def itw_rows():
    for f in sorted(glob.glob(os.path.join(ROOT, "itw", "data", "test-*.parquet"))):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["audio", "notes"]).to_pylist():
                n = json.loads(r["notes"])
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                yield {"ds": "itw", "id": n["utterance_id"], "y": int(n["label"] == "spoof"), "group": n["speaker"],
                       "gen": "itw-" + n["label"]}, x, sr


def gary_rows():
    for y, kind in ((0, "real"), (1, "fake")):
        for f in sorted(glob.glob(os.path.join(ROOT, "gary", kind, "*.flac"))):
            stem = os.path.basename(f)[:-5]
            group = re.split(r"_(?:c_|p2_)?part_", stem)[0]  # source video (real) or TTS script (fake)
            x, sr = sf.read(f, dtype="float32")
            yield {"ds": "gary", "id": stem, "y": y, "group": group, "gen": stem.split("_")[0]}, x, sr


def speaker_of(source, original_file):
    """Asphalon group: the speaker where the source has one, else the recording; a Sesame clone shares the group of
    the People's Speech clip it was made from, so a voice and its clone never land in two splits."""
    stem = os.path.splitext(os.path.basename(original_file or ""))[0]
    if source == "librispeech":
        return "ls:" + stem.split("-")[0]
    if source == "crema_d":
        return "crema:" + stem.split("_")[0]
    if source in ("peoples_speech", "csm_clone"):
        return "ps:" + re.sub(r"(?:[_-]\d+)+$", "", stem)
    return source + ":" + stem


def asph_rows():
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(os.path.join(ROOT, "asphalon-deepfake-audio", "data", "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["audio", "label", "source", "original_file"]):
            for r in b.to_pylist():
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                yield {"ds": "asph", "id": r["original_file"] + "#" + r["source"], "y": int(r["label"]),
                       "group": speaker_of(r["source"], r["original_file"]), "gen": "asph-" + r["source"]}, x, sr


def hailuo_rows(n=600):
    import pyarrow.parquet as pq

    k = 0
    for f in sorted(glob.glob(os.path.join(ROOT, "hailuo-ai-voices", "data", "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["audio", "voice", "language"]):
            for r in b.to_pylist():
                if k >= n:
                    return
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                k += 1
                yield {"ds": "hailuo", "id": f"hailuo{k}", "y": 1, "group": str(r["voice"]), "gen": "hailuo-" + str(r["language"]),
                       "split": "unseen"}, x, sr


FEAT_NEW, META_NEW, FEAT_NEW_AUG = (os.path.join(ROOT, f) for f in ("features_new.npy", "meta_new.json", "features_new_aug.npy"))


def extract_new(batch=32):
    """Round 2 (tools/fetch_new_av.py): Asphalon (train / dev / test by speaker) and Hailuo (test only). Clean and
    playback-chain features in one pass, same windowing as extract()."""
    rng = np.random.default_rng(8)
    meta, feats, aug, buf, bmeta = [], [], [], [], []

    def flush():
        if buf:
            feats.append(V.embed(buf).numpy()); aug.append(V.embed([playback_chain(w, rng) for w in buf]).numpy())
            meta.extend(bmeta); buf.clear(), bmeta.clear()

    for src in (asph_rows, hailuo_rows):
        for i, (m, x, sr) in enumerate(src()):
            x = to_mono16k(x if x.ndim == 1 else x.mean(1), sr)
            if len(x) < SR_MIN:
                continue
            m["dur"] = round(len(x) / V.SR, 2)
            buf.append(V.windows(x)[0]), bmeta.append(m)
            if len(buf) == batch:
                flush()
            if i % 1000 == 0:
                print(m["ds"], i, flush=True)
        flush()
    np.save(FEAT_NEW, np.concatenate(feats)), np.save(FEAT_NEW_AUG, np.concatenate(aug))
    json.dump(meta, open(META_NEW, "w"))
    print("new features", len(meta), {d: sum(m["ds"] == d for m in meta) for d in ("asph", "hailuo")})


def extract(batch=32):
    meta, feats, buf, bmeta = [], [], [], []

    def flush():
        if buf:
            feats.append(V.embed(buf).numpy())
            meta.extend(bmeta)
            buf.clear(), bmeta.clear()

    for src in (itw_rows, gary_rows):
        for i, (m, x, sr) in enumerate(src()):
            x = to_mono16k(x, sr)
            if len(x) < SR_MIN:
                continue
            m["dur"] = round(len(x) / V.SR, 2)
            buf.append(V.windows(x)[0]), bmeta.append(m)  # first 4 s window, as the app sees a 4 s capture
            if len(buf) == batch:
                flush()
            if i % 2000 == 0:
                print(m["ds"], i, flush=True)
        flush()
    np.save(FEAT, np.concatenate(feats))
    json.dump(meta, open(META, "w"))
    print("features", np.load(FEAT, mmap_mode="r").shape)


SR_MIN = 8000  # skip clips under 0.5 s
FEAT_AUG = os.path.join(ROOT, "features_aug.npy")


def playback_chain(x, rng):
    """Simulate a laptop playback + loopback chain: random EQ (speaker 'enhancements'), a resampling round trip,
    sometimes a low-pass, light compression and faint noise. Real loopback audio of synthetic speech scored far lower
    than the file itself (1.0 -> 0.02-0.6), so the head must not rely on what these steps destroy."""
    from scipy import signal

    fs = V.SR
    for _ in range(rng.integers(1, 4)):  # peaking EQ bands
        f0, gain, q = rng.uniform(150, 6000), rng.uniform(-12, 12), rng.uniform(0.5, 2.0)
        A, w0 = 10 ** (gain / 40), 2 * np.pi * f0 / fs
        al = np.sin(w0) / (2 * q)
        b_ = [1 + al * A, -2 * np.cos(w0), 1 - al * A]
        a_ = [1 + al / A, -2 * np.cos(w0), 1 - al / A]
        x = signal.lfilter(b_, a_, x)
    mid = int(rng.choice([22050, 44100, 48000]))
    x = signal.resample_poly(signal.resample_poly(x, mid, fs), fs, mid)
    if rng.random() < 0.4:
        x = signal.sosfilt(signal.butter(6, rng.uniform(5000, 7600), fs=fs, output="sos"), x)
    if rng.random() < 0.5:  # soft-knee compression
        k = rng.uniform(1.5, 4)
        x = np.tanh(k * x / (np.abs(x).max() + 1e-6)) / np.tanh(k)
    x = x + rng.normal(0, 1, len(x)) * np.sqrt(np.mean(x ** 2)) * 10 ** (-rng.uniform(30, 50) / 20)
    return x.astype(np.float32)


def extract_aug(batch=32):
    """One playback-chain copy of every clip, same order as meta.json (features_aug.npy)."""
    rng = np.random.default_rng(7)
    feats, buf, n = [], [], 0
    for src in (itw_rows, gary_rows):
        for i, (m, x, sr) in enumerate(src()):
            x = to_mono16k(x, sr)
            if len(x) < SR_MIN:
                continue
            buf.append(playback_chain(V.windows(x)[0], rng))
            n += 1
            if len(buf) == batch:
                feats.append(V.embed(buf).numpy()); buf = []
            if i % 2000 == 0:
                print("aug", m["ds"], i, flush=True)
    if buf:
        feats.append(V.embed(buf).numpy())
    np.save(FEAT_AUG, np.concatenate(feats))
    print("aug features", n)


def train_head(X, y, Xd, yd, epochs=40, lr=1e-3, wd=1e-2, seed=0):
    """BCE with class balancing; keeps the epoch with the best dev EER."""
    torch.manual_seed(seed)
    dev = V.device()
    h = V.Head().to(dev)
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))  # stay in RAM; batches go to the GPU (VRAM is shared)
    pos_w = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), device=dev)
    best, state = 9.0, None
    for ep in range(epochs):
        h.train()
        for idx in torch.randperm(len(Xt)).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(h(Xt[idx].to(dev)), yt[idx].to(dev), pos_weight=pos_w)
            opt.zero_grad(), loss.backward(), opt.step()
        e = eer(yd, predict(h, Xd))
        if e < best:
            best, state = e, {k: v.detach().cpu().clone() for k, v in h.state_dict().items()}
    h.load_state_dict(state)
    return h.cpu().eval(), best


@torch.no_grad()
def predict(h, X):
    h.eval()
    dev = next(h.parameters()).device
    return np.concatenate([torch.sigmoid(h(torch.from_numpy(c).to(dev))).cpu().numpy() for c in np.array_split(X, max(1, len(X) // 512))])


def row(name, y, s, groups=None):
    from metrics import bootstrap_ci

    lo, hi = bootstrap_ci(auc, y, s, n=300, groups=groups)
    e = eer(y, s)
    fpr = float(np.mean(s[y == 0] > 0.5)) if (y == 0).any() else float("nan")
    fnr = float(np.mean(s[y == 1] <= 0.5)) if (y == 1).any() else float("nan")
    return f"| {name} | {len(y)} ({int(y.sum())} AI) | {auc(y, s):.3f} [{lo:.3f}-{hi:.3f}] | {e:.1%} | {fpr:.1%} | {fnr:.1%} |"


def loopback_set(name="loopback_test"):
    """Embeddings of a real-chain set (tools/record_loopback.py) -> (X, y, speaker, groups), or None."""
    d = os.path.join(ROOT, name)
    if not os.path.exists(os.path.join(d, "meta.json")):
        return None
    info = json.load(open(os.path.join(d, "meta.json")))
    clips = [V.windows(to_mono16k(*sf.read(os.path.join(d, c["file"]), dtype="float32")))[0] for c in info["clips"]]
    X = np.concatenate([V.embed(clips[i:i + 32]).numpy() for i in range(0, len(clips), 32)])
    return X, np.array([c["y"] for c in info["clips"]]), info["speaker"], [c["ds"] + ":" + c["group"] for c in info["clips"]]


class Rows:
    """Feature files used as one array, read from disk on demand: only the rows asked for are loaded (RAM is short).
    Index with a boolean mask or sorted row numbers."""

    def __init__(self, *paths):
        self.parts = [np.load(p, mmap_mode="r") for p in paths]
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])
        self.shape = (int(self.starts[-1]),) + self.parts[0].shape[1:]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, k):
        idx = np.arange(self.shape[0])[k]
        out, o = np.empty((len(idx),) + self.shape[1:], np.float16), 0
        for p, s, e in zip(self.parts, self.starts[:-1], self.starts[1:]):
            sel = idx[(idx >= s) & (idx < e)] - s
            out[o:o + len(sel)] = p[sel]
            o += len(sel)
        return out


def pred(h, X, mask, chunk=4096):
    """predict() over the masked rows of a Rows, a chunk at a time."""
    idx = np.flatnonzero(mask)
    return np.concatenate([predict(h, X[idx[i:i + chunk]]) for i in range(0, len(idx), chunk)]) if len(idx) else np.zeros(0)


def main_train():
    new = os.path.exists(FEAT_NEW)
    X = Rows(FEAT, *([FEAT_NEW] if new else []))
    Xa = Rows(FEAT_AUG, *([FEAT_NEW_AUG] if new else [])) if os.path.exists(FEAT_AUG) else None
    meta = json.load(open(META)) + (json.load(open(META_NEW)) if new else [])
    y = np.array([m["y"] for m in meta])
    ds = np.array([m["ds"] for m in meta])
    grp = np.array([m["ds"] + ":" + m["group"] for m in meta])
    sp = np.array([m.get("split") or split_of(g) for m, g in zip(meta, grp)])  # Hailuo: "unseen", test only
    gen = np.array([m["gen"] for m in meta])
    # clean recordings, Audio Enhancements off (the overnight sets had a YouTube tab mixed in: train_data/contaminated_youtube)
    lb, lbt, lb2 = loopback_set("loopback_test_clean_noenh"), loopback_set("loopback_train_clean_noenh"), loopback_set("loopback_test2_clean_noenh")
    if lbt is not None:  # real-chain train recordings: 15% of their groups become a real-chain DEV set for model choice
        lbt_dev = np.array([split_of(g + "#lbdev", test=0.0, dev=0.15) == "dev" for g in lbt[3]])  # salted: all are train-split groups
        assert len(set(lbt[1][lbt_dev])) == 2 and len(set(lbt[1][~lbt_dev])) == 2, "real-chain dev/train need both classes"
    out = ["# Voice detector training report", "",
           "Frozen wav2vec2 XLS-R 300M (" + V.REVISION[:8] + ") + trained head (`voice_ssl.py`). One 4 s window per clip, "
           "loudness-normalised. Splits are group-disjoint (itw: speaker, gary: source video / TTS script). "
           "'+aug' = trained on clean clips plus one simulated playback-chain copy of each (EQ, resampling, low-pass, "
           "compression, noise). 'Real loopback' = held-out test clips played through this laptop's speakers and "
           "recorded back, the path the app uses ('+real-chain' also trains on such recordings of TRAIN-split clips, 4x "
           "weighted; the shipped model is chosen by EER on a real-chain DEV set, ties broken by fewer real voices called AI there). "
           "All real-speaker sets were recorded with Windows Audio Enhancements off and a silence check before every clip; "
           "the 22-23 Dec sets had a forgotten YouTube tab mixed in and are not used. Threshold 0.5 for FPR/FNR; EER is threshold-free.", "",
           "| Model | Test set | n | AUC [95% CI, by group] | EER | FPR (real called AI) | FNR (AI missed) |", "|---|---|---|---|---|---|---|"]
    m = lambda d, s: (ds == d if d != "all" else ds != "") & (sp == s)
    both = lambda k: (np.concatenate([X[k], Xa[k]]), np.concatenate([y[k], y[k]])) if Xa is not None else (X[k], y[k])

    for a, b in (("itw", "gary"), ("gary", "itw")):  # cross-dataset: the honest "new kind of audio" number
        h, _ = train_head(*both(m(a, "train")), *both(m(a, "dev")))
        out.append("| +aug | " + row(f"cross: train {a} -> all of {b}", y[ds == b], pred(h, X, ds == b), grp[ds == b])[2:])
    tr, dv, te = m("all", "train"), m("all", "dev"), sp == "test"
    models = {"clean": train_head(X[tr], y[tr], X[dv], y[dv])}
    if Xa is not None:
        models["+aug"] = train_head(*both(tr), *both(dv))
    if lbt is not None:
        (Xt, yt) = both(tr)  # early-stops on the ordinary dev set like the others, so the real-chain dev choice is fair
        models["+aug+real-chain"] = train_head(np.concatenate([Xt] + [lbt[0][~lbt_dev]] * 4), np.concatenate([yt] + [lbt[1][~lbt_dev]] * 4),
                                               *both(dv))
    before = os.path.exists(V.HEAD)
    if before:  # the head shipped now, scored on the same sets: the before / after comparison
        V._head = None
        models = {"shipped before (round 1)": (V.head().float().eval(), float("nan")), **models}
    unseen = sp == "unseen"
    real_te = te & (y == 0) & (ds == "asph")
    for name, (h, _) in models.items():
        s = np.full(len(y), np.nan)
        s[te | unseen] = pred(h, X, te | unseen)
        for d in ("itw", "gary") + (("asph",) if new else ()):
            out.append(f"| {name} | " + row(f"held-out {d}", y[m(d, 'test')], s[m(d, 'test')], grp[m(d, 'test')])[2:])
        if new and unseen.any():
            k = unseen | real_te
            out.append(f"| {name} | " + row("**unseen Hailuo TTS vs held-out Asphalon real**", y[k], s[k], grp[k])[2:])
        if Xa is not None:
            out.append(f"| {name} | " + row("held-out, simulated playback chain", y[te], pred(h, Xa, te), grp[te])[2:])
        if lbt is not None:
            out.append(f"| {name} | " + row("real loopback DEV (model choice)", lbt[1][lbt_dev], predict(h, lbt[0][lbt_dev]), np.array(lbt[3])[lbt_dev])[2:])
        if lb is not None:
            out.append(f"| {name} | " + row(f"**real loopback TEST** ({lb[2]})", lb[1], predict(h, lb[0]), lb[3])[2:])
        if lb2 is not None:
            out.append(f"| {name} | " + row("**real loopback TEST 2** (fresh clips, recorded after the choice)", lb2[1], predict(h, lb2[0]), lb2[3])[2:])
    if os.environ.get("VOICE_SHIP"):  # a choice made outside this rule; the report says so
        name = os.environ["VOICE_SHIP"]
        out += ["", f"Choice override: **{name}** was picked after TEST 1 was seen (the dev-set rule picked a model with "
                "far worse TEST 1; the real-chain dev set has only 37 AI clips). TEST 2 was recorded afterwards and is the clean number."]
    elif lbt is not None:  # choose on the real-chain dev set (Rule 3), never on test
        models.pop("shipped before (round 1)", None)  # only freshly trained heads compete; the old one is the baseline
        sd = {k: predict(models[k][0], lbt[0][lbt_dev]) for k in models}  # ties (tiny dev set): fewer real voices called AI
        name = min(models, key=lambda k: (eer(lbt[1][lbt_dev], sd[k]), np.mean(sd[k][lbt[1][lbt_dev] == 0] > 0.5)))
    else:
        name = "+aug" if "+aug" in models else "clean"
    h, dev_eer = models[name]
    th = 0.5
    if lbt is not None:  # threshold: lowest one that calls <= 5% of real voices AI on the real-speaker DEV set
        sd, yd = predict(h, lbt[0][lbt_dev]), lbt[1][lbt_dev]
        th = float(min([t for t in np.arange(0.5, 0.999, 0.005) if np.mean(sd[yd == 0] > t) <= 0.05], default=0.995))
        out += ["", f"Threshold {th:.3f} (real-speaker dev: <= 5% of real voices called AI)."]
        if lb is not None:
            st = predict(h, lb[0])
            out.append(f"Real-speaker TEST at that threshold: real called AI {np.mean(st[lb[1] == 0] > th):.1%}, "
                       f"AI missed {np.mean(st[lb[1] == 1] <= th):.1%}.")
    s = np.full(len(y), np.nan)
    s[te | unseen] = pred(h, X, te | unseen)
    out += ["", f"Shipped model: **{name}** (dev EER {dev_eer:.1%}). Clips train/dev/test: {int(tr.sum())}/{int(dv.sum())}/{int(te.sum())}.",
            "", "## Shipped model, held-out test, per source (share called AI at 0.5)", "", "| Source | n | called AI |", "|---|---|---|"]
    for g in sorted(set(gen[te | unseen])):
        k = (te | unseen) & (gen == g)
        out.append(f"| {g} | {int(k.sum())} | {np.mean(s[k] > 0.5):.1%} |")
    w = torch.softmax(h.w.detach(), 0).numpy()
    out += ["", "Layer weights (top 5): " + ", ".join(f"L{i} {w[i]:.2f}" for i in np.argsort(-w)[:5])]
    os.makedirs(os.path.dirname(V.HEAD), exist_ok=True)
    torch.save({"config": {"layers": 25, "dim": 1024, "hidden": 256, "drop": 0.3}, "state": h.state_dict(),
                "encoder": V.ENCODER, "revision": V.REVISION, "trained_on": name, "threshold": th}, V.HEAD)
    open(REPORT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    {"extract": extract, "extract_aug": extract_aug, "extract_new": extract_new, "train": main_train}[sys.argv[1]]()
