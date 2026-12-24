"""Round 3 of the voice head: robustness to the speaker 'Audio enhancements' chain + recent TTS / voice-clone systems.
Authorised by Rushi in chat on 2026-12-24 ("the video and audios are not soo accurate train it first"); this does not
touch DATASET_APPROVED.txt. Data: tools/fetch_voice_r3.py (licences there) + round 1 (itw, gary) + Asphalon shard 0.

Why: the app hears audio through Windows loopback AFTER the driver's effects. With Realtek Audio Enhancements on,
real-chain AUC fell to ~0.69, and every real-chain training / test recording was made with them off. Nothing is
recorded here: enhance() simulates the chain (loudness equalisation, bass boost, presence / treble EQ, virtual
surround, room reverb, compression, limiter, codec, 48 kHz device rate) and is applied to real and AI speech alike.

  python -I tools/train_voice_r3.py extract   # embeddings of every source, clean + one enhance() copy (GPU)
  python -I tools/train_voice_r3.py train     # before / after report (before = models/voice_head.pt as it is now);
                                              # saves models/voice_head_r3.pt. Shipping = copying it over voice_head.pt
"""
import glob
import io
import json
import os
import re
import sys
import tarfile
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.enhance_chain import PRESETS, _job, enhance  # noqa: E402

if __name__ != "__mp_main__":  # the spawned chain workers re-import this file: keep torch out of them (RAM is short)
    import torch

    import voice_ssl as V
    from metrics import auc, bootstrap_ci, eer
    from tools.train_voice import FEAT, FEAT_AUG, META, ROOT, SR_MIN, gary_rows, itw_rows, predict, split_of
    from voice import to_mono16k

R3 = r"D:\Downloads\LiveLens_app_v2\train_data\voice_r3"
FE = os.path.join(R3, "features")
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "voice_training.md")
UNSEEN = {"f5mg"}  # whole systems held out: test only, never trained on


# ---------------------------------------------------------------- sources: (meta, samples, sr)

def speaker_of(source, original_file):
    """Asphalon group: the speaker where the source has one, else the recording; a Sesame clone shares the group of the
    People's Speech clip it was made from, so a voice and its clone never land in two splits."""
    stem = os.path.splitext(os.path.basename(original_file or ""))[0]
    if source == "librispeech":
        return "ls:" + stem.split("-")[0]
    if source == "crema_d":
        return "crema:" + stem.split("_")[0]
    if source in ("peoples_speech", "csm_clone"):
        return "ps:" + re.sub(r"(?:[_-]\d+)+$", "", stem)
    return source + ":" + stem


def _pq(pattern, cols):
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(pattern)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=32, columns=cols):
            yield from b.to_pylist()


def asph_rows():
    for r in _pq(os.path.join(ROOT, "asphalon-deepfake-audio", "data", "*.parquet"), ["audio", "label", "source", "original_file"]):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        yield {"ds": "asph", "id": r["original_file"] + "#" + r["source"], "y": int(r["label"]),
               "group": speaker_of(r["source"], r["original_file"]), "gen": "asph-" + r["source"]}, x, sr


def asv5_rows():
    for r in _pq(os.path.join(R3, "asv5", "data", "*.parquet"), ["audio", "label", "notes"]):
        n = json.loads(r["notes"])
        y = int(r["label"] == 1 or r["label"] == "spoof")
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        yield {"ds": "asv5", "id": n["utterance_id"], "y": y, "group": n["speaker_id"],
               "gen": "asv5-" + ("bonafide" if y == 0 else n.get("attack_id", "spoof"))}, x, sr


def el4_rows():
    for f in sorted(glob.glob(os.path.join(R3, "el4", "raw", "audio-*.tar"))):
        with tarfile.open(f) as t:
            for m in sorted((m for m in t.getmembers() if m.isfile()), key=lambda m: m.name):
                stem, ext = os.path.splitext(m.name)
                if ext.lower() not in (".flac", ".wav", ".mp3", ".ogg", ".opus"):
                    continue
                voice = stem.rsplit("-", 1)[-1]  # elv4-r00-s001-en-07725-<ElevenLabs voice id>
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
                yield {"ds": "el4", "id": stem, "y": 1, "group": voice, "gen": "elevenlabs-v4"}, x, sr


def elacc_rows():
    import csv

    for r in csv.DictReader(open(os.path.join(R3, "elacc", "metadata.csv"), encoding="utf-8")):
        f = os.path.join(R3, "elacc", r["file_name"])
        if os.path.exists(f):
            x, sr = sf.read(f, dtype="float32")
            yield {"ds": "elacc", "id": r["file_name"], "y": 1, "group": r["speaker_name"], "gen": "elevenlabs-accent"}, x, sr


def eluk_rows():
    p = os.path.join(R3, "eluk", "elevenlabs_dataset.zip")
    if not os.path.exists(p):
        return
    with zipfile.ZipFile(p) as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith((".wav", ".mp3", ".flac", ".ogg"))):
            x, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32")
            # one voice; grouped by file, so this set measures the voice, not a new speaker (said in the report)
            yield {"ds": "eluk", "id": name, "y": 1, "group": os.path.basename(name), "gen": "elevenlabs-uk"}, x, sr


def f5mg_rows():
    for f in sorted(glob.glob(os.path.join(R3, "f5mg", "*", "*.wav"))):
        x, sr = sf.read(f, dtype="float32")
        sysname = os.path.basename(os.path.dirname(f))
        yield {"ds": "f5mg", "id": sysname + "/" + os.path.basename(f), "y": 1, "group": sysname, "gen": sysname}, x, sr


def old_rows():
    yield from itw_rows()
    yield from gary_rows()


SOURCES = {"old": old_rows, "asph": asph_rows, "asv5": asv5_rows, "el4": el4_rows, "elacc": elacc_rows, "eluk": eluk_rows,
           "f5mg": f5mg_rows}


def extract(names=None, batch=16):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(10) as pool:  # the chain is CPU-heavy (~0.15 s a clip); the GPU embeds meanwhile
        _extract(pool, names, batch)


def _extract(pool, names, batch):
    """Per source: features_<src>.npy (clean; round 1's features.npy is reused for 'old'), features_<src>_enh.npy (one
    enhance() copy, seeded per source) and meta_<src>.json. Same first 4 s window as tools/train_voice.py."""
    os.makedirs(FE, exist_ok=True)
    for src in names or SOURCES:
        out = os.path.join(FE, f"features_{src}_enh.npy")
        if os.path.exists(out):
            continue
        seed = [sum(map(ord, src)) * 10 ** 6]  # one fixed stream of per-clip seeds per source
        meta, buf, bmeta = [], [], []
        raw = {k: open(os.path.join(FE, f"{src}_{k}.raw"), "wb") for k in (("enh",) if src == "old" else ("clean", "enh"))}

        def flush():  # straight to disk: RAM is short
            if buf:
                if src != "old":
                    raw["clean"].write(V.embed(buf).numpy().tobytes())
                raw["enh"].write(V.embed(list(pool.map(_job, [(w, seed[0] + k) for k, w in enumerate(buf)]))).numpy().tobytes())
                seed[0] += len(buf)
                meta.extend(bmeta), buf.clear(), bmeta.clear()

        try:
            for i, (m, x, sr) in enumerate(SOURCES[src]()):
                x = to_mono16k(x, sr)
                if len(x) < SR_MIN:
                    continue
                buf.append(V.windows(x)[0]), bmeta.append(m)
                if len(buf) == batch:
                    flush()
                if i % 1000 == 0:
                    print(src, i, flush=True)
            flush()
        except FileNotFoundError as e:
            print(src, "missing", e)
        for f in raw.values():
            f.close()
        if not meta:
            print(src, "no clips")
            continue
        if src == "old":
            assert [(m["ds"], m["id"]) for m in meta] == [(m["ds"], m["id"]) for m in json.load(open(META))], "order differs from meta.json"
        for k in raw:  # .raw -> .npy, a chunk at a time
            r = np.memmap(os.path.join(FE, f"{src}_{k}.raw"), np.float16, "r", shape=(len(meta), 25, 1024))
            dst = out if k == "enh" else os.path.join(FE, f"features_{src}.npy")
            mm = np.lib.format.open_memmap(dst + ".part.npy", "w+", np.float16, r.shape)
            for i in range(0, len(r), 2048):
                mm[i:i + 2048] = r[i:i + 2048]
            mm.flush()
            del mm, r
            os.replace(dst + ".part.npy", dst)
            os.remove(os.path.join(FE, f"{src}_{k}.raw"))
        json.dump(meta, open(os.path.join(FE, f"meta_{src}.json"), "w"))
        print(src, "clips", len(meta), flush=True)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- loopback recordings (real chain, enhancements off)

def loopback(name, preset=None, seed=0):
    """(X, y, groups) of a real-chain set; preset: offline 'enhancements on' version; 'random': one enhance() per clip."""
    d = os.path.join(ROOT, name)
    info = json.load(open(os.path.join(d, "meta.json")))
    rng, clips = np.random.default_rng(seed), []
    for c in info["clips"]:
        x, sr = sf.read(os.path.join(d, c["file"]), dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        if preset is not None:
            x = enhance(x, rng, sr, None if preset == "random" else preset)
        clips.append(V.windows(to_mono16k(x, sr))[0])
    X = np.concatenate([V.embed(clips[i:i + 16]).numpy() for i in range(0, len(clips), 16)])
    return X, np.array([c["y"] for c in info["clips"]]), np.array([c["ds"] + ":" + c["group"] for c in info["clips"]])


def extract_loopback():
    out = os.path.join(FE, "loopback.npz")
    if os.path.exists(out):
        return
    sets = {}
    for name in ("loopback_train_clean_noenh",):
        for tag, pre, seed in (("clean", None, 0), ("enh1", "random", 11), ("enh2", "random", 12)):
            sets[f"{name}|{tag}"] = loopback(name, pre, seed)
    for name in ("loopback_test_clean_noenh", "loopback_test2_clean_noenh"):
        sets[f"{name}|clean"] = loopback(name)
        for i, (k, p) in enumerate(PRESETS.items()):
            sets[f"{name}|{k}"] = loopback(name, p, 100 + i)
    np.savez(out, **{f"{k}#{j}": v for k, t in sets.items() for j, v in enumerate(t)})


def load_loopback():
    z = np.load(os.path.join(FE, "loopback.npz"))
    keys = sorted({k.rsplit("#", 1)[0] for k in z.files})
    return {k: tuple(z[f"{k}#{j}"] for j in range(3)) for k in keys}


# ---------------------------------------------------------------- training and report

def load_all():
    """meta list, clean rows, enhanced rows (memory-mapped; rows are copied out on use)."""
    meta, clean, enh = [], [], []
    for src in SOURCES:
        mp = os.path.join(FE, f"meta_{src}.json")
        if not os.path.exists(mp):
            continue
        meta += json.load(open(mp))
        clean.append(np.load(FEAT if src == "old" else os.path.join(FE, f"features_{src}.npy"), mmap_mode="r"))
        enh.append(np.load(os.path.join(FE, f"features_{src}_enh.npy"), mmap_mode="r"))
    return meta, clean, enh


def take(parts, idx, out=None):
    """Rows idx (sorted global row numbers) out of a list of memory-mapped parts (into out, if given)."""
    out = np.empty((len(idx),) + parts[0].shape[1:], np.float16) if out is None else out
    o, s = 0, 0
    for p in parts:
        sel = idx[(idx >= s) & (idx < s + len(p))] - s
        out[o:o + len(sel)] = p[sel]
        o, s = o + len(sel), s + len(p)
    return out


def gpu_fill(parts, idx, out, o, chunk=2048):
    """Copy rows idx of memory-mapped parts into the GPU tensor out from row o, a chunk at a time; returns the next row."""
    for i in range(0, len(idx), chunk):
        c = take(parts, idx[i:i + chunk])
        out[o:o + len(c)] = torch.from_numpy(c).to(out.device)
        o += len(c)
    return o


def train_head_gpu(X, y, Xd, yd, epochs=40, lr=1e-3, wd=1e-2, seed=0):
    """tools/train_voice.train_head with the training rows (X) already on the GPU. Keeps the epoch with the best dev EER."""
    torch.manual_seed(seed)
    h = V.Head().to(X.device)
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
    yt = torch.from_numpy(y.astype(np.float32)).to(X.device)
    pos_w = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), device=X.device)
    best, state = 9.0, None
    for ep in range(epochs):
        h.train()
        for idx in torch.randperm(len(X), device=X.device).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(h(X[idx]), yt[idx], pos_weight=pos_w)
            opt.zero_grad(), loss.backward(), opt.step()
        e = eer(yd, predict(h, Xd))
        if e < best:
            best, state = e, {k: v.detach().cpu().clone() for k, v in h.state_dict().items()}
    h.load_state_dict(state)
    return h.cpu().eval(), best


def shifted(s, th):
    """Scores as the app sees them: voice_ssl.head() moves the calibrated threshold to 0.5."""
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return 1 / (1 + np.exp(-(np.log(s / (1 - s)) - np.log(th / (1 - th)))))


def row(model, name, y, s, groups):
    """s: app-scale scores. FPR / FNR at 0.5, 'Likely AI' share of real voices at the app's 0.6."""
    real, ai = s[y == 0], s[y == 1]
    if len(set(y)) == 2:
        lo, hi = bootstrap_ci(auc, y, s, n=300, groups=groups)
        a = f"{auc(y, s):.3f} [{lo:.3f}-{hi:.3f}] | {eer(y, s):.1%}"
    else:
        a = "- | -"
    f = lambda v: f"{v:.1%}" if v == v else "-"
    return (f"| {model} | {name} | {len(y)} ({int(y.sum())} AI) | {a} | {f(np.mean(real > 0.5) if len(real) else np.nan)} | "
            f"{f(np.mean(real > 0.6) if len(real) else np.nan)} | {f(np.mean(ai <= 0.5) if len(ai) else np.nan)} |")


def main_train():
    meta, clean, enh = load_all()
    lb = load_loopback()
    y = np.array([m["y"] for m in meta])
    ds = np.array([m["ds"] for m in meta])
    gen = np.array([m["gen"] for m in meta])
    grp = np.array([m["ds"] + ":" + m["group"] for m in meta])
    sp = np.array(["unseen" if d in UNSEEN else split_of(g) for d, g in zip(ds, grp)])
    rng = np.random.default_rng(0)
    # RAM and the shared GPU are short: round 1's itw and ASVspoof 5's spoofs are subsampled to 30%
    keep = (rng.random(len(y)) < 0.3) | ~((ds == "itw") | ((ds == "asv5") & (y == 1)))
    tr, dv = np.flatnonzero(keep & (sp == "train")), np.flatnonzero(keep & (sp == "dev"))
    Xdv, ydv = np.concatenate([take(clean, dv), take(enh, dv)]), np.concatenate([y[dv], y[dv]])

    lt = "loopback_train_clean_noenh"
    lbg = lb[f"{lt}|clean"][2]
    lb_dev = np.array([split_of(g + "#lbdev", test=0.0, dev=0.15) == "dev" for g in lbg])  # same salted rule as round 1
    lbX = {t: lb[f"{lt}|{t}"][0] for t in ("clean", "enh1", "enh2")}
    lby = lb[f"{lt}|clean"][1]
    # real-chain DEV for the choice: its clips as recorded + one random-enhancement copy
    rcX, rcy = np.concatenate([lbX["clean"][lb_dev], lbX["enh1"][lb_dev]]), np.concatenate([lby[lb_dev]] * 2)
    L = np.concatenate([lbX[t][~lb_dev] for t in ("clean", "enh1", "enh2")])  # real-chain train: as recorded + 2 enhanced
    Ly = np.concatenate([lby[~lb_dev]] * 3)
    old = tr[(tr < len(clean[0])) & (ds[tr] == "gary")]  # gary (small) also keeps its round-1 playback-chain copy
    W = 4
    # the training rows go straight to the GPU (~2 GB fp16): in RAM they paged and training crawled
    Xt = torch.empty((2 * len(tr) + len(old) + W * len(L),) + L.shape[1:], dtype=torch.float16, device=V.device())
    o = 0
    for parts, idx in ((clean, tr), (enh, tr), ([np.load(FEAT_AUG, mmap_mode="r")], old)):
        o = gpu_fill(parts, idx, Xt, o)
    B = o
    for i in range(W):
        Xt[B + i * len(L):B + (i + 1) * len(L)] = torch.from_numpy(L).to(Xt.device)
    yt = np.concatenate([y[tr], y[tr], y[old]] + [Ly] * W)

    V._head = None
    before = V.head().float().eval()  # applies the shipped threshold; scores below are on the app's scale
    models, dev_eer = {"before (shipped)": (before, 0.5)}, {}
    for w in (2, 4):  # real-chain recordings weighted w times (a view of the first rows: no copy)
        n = B + w * len(L)
        h, _ = train_head_gpu(Xt[:n], yt[:n], Xdv, ydv)
        sd = predict(h, rcX)
        # threshold: lowest that calls <= 5% of real voices AI on the real-chain dev set (as round 1)
        th = float(min([t for t in np.arange(0.5, 0.999, 0.005) if np.mean(sd[rcy == 0] > t) <= 0.05], default=0.995))
        models[f"r3 (real-chain x{w})"] = (h, th)
        dev_eer[f"r3 (real-chain x{w})"] = eer(ydv, predict(h, Xdv))
        torch.cuda.empty_cache()
    del Xt, Xdv
    torch.cuda.empty_cache()
    sdev = {k: shifted(predict(h, rcX), th) for k, (h, th) in models.items()}
    cand = [k for k in models if k.startswith("r3")]  # the real-chain dev set is small: average with the ordinary dev EER
    name = min(cand, key=lambda k: (eer(rcy, sdev[k]) + dev_eer[k]) / 2)

    te = np.flatnonzero((sp == "test") | (sp == "unseen"))
    Xte, Xte_e = take(clean, te), take(enh, te)
    out = ["", "## Round 3 (2026-12-24): speaker-enhancement robustness + recent TTS", "",
           "Asked for by Rushi on 2026-12-24 (\"the video and audios are not soo accurate train it first\"). Code: "
           "`tools/train_voice_r3.py`, data: `tools/fetch_voice_r3.py`. Nothing was recorded or played on the user's PC. "
           "`enhance()` simulates the driver chain at 48 kHz (lossy codec, bass / presence / treble EQ, virtual surround, "
           "room reverb, loudness equalisation (AGC), limiter, clipping, noise) and the app's 48->16 kHz resampling; every "
           "training clip gets one random copy, real and AI alike. 'enh A/B' = two FIXED presets applied offline to the real "
           "loopback TEST recordings (made with enhancements off) to stand in for enhancements on: same effect family as "
           "training, so this is optimistic about the real Realtek chain, which could not be measured. "
           "Splits are group-disjoint (speaker / voice / video); F5-TTS and MaskGCT are whole systems "
           "never trained on ('unseen'). Scores are on the app's scale (calibrated threshold moved to 0.5). "
           "FPR 0.6 = real voices shown 'Likely AI' (the app's band and early-stop level).", "",
           f"Choice on DEV only: mean of the real-chain dev EER (clean + one random enhancement copy, {len(rcy)} clips) and "
           f"the ordinary dev EER (clean + enhanced, {len(ydv)} clips): **{name}** (" +
           ", ".join(f"{k}: {eer(rcy, sdev[k]):.1%} / {dev_eer[k]:.1%}" for k in cand) + "). "
           f"Thresholds: " + ", ".join(f"{k} {th:.3f}" for k, (_, th) in models.items()) + ".", "",
           "| Model | Test set | n | AUC [95% CI, by group] | EER | FPR 0.5 | FPR 0.6 (Likely AI) | FNR 0.5 |",
           "|---|---|---|---|---|---|---|---|"]
    per = {}
    for k in ("before (shipped)", name):
        h, th = models[k]
        s, se = shifted(predict(h, Xte), th), shifted(predict(h, Xte_e), th)
        for t in ("clean", *PRESETS):
            for nm in ("loopback_test_clean_noenh", "loopback_test2_clean_noenh"):
                X, yy, gg = lb[f"{nm}|{t}"]
                label = ("**real loopback " + ("TEST" if "test_" in nm else "TEST 2") + "**") + ("" if t == "clean" else f", {t}")
                out.append(row(k, label, yy, shifted(predict(h, X), th), gg))
        for d in ("itw", "gary", "asph", "asv5", "el4", "elacc", "eluk"):
            m = (ds[te] == d) & (sp[te] == "test")
            if m.any():
                out.append(row(k, f"held-out {d}", y[te][m], s[m], grp[te][m]))
                out.append(row(k, f"held-out {d}, simulated chain", y[te][m], se[m], grp[te][m]))
        u = sp[te] == "unseen"
        realte = (sp[te] == "test") & (y[te] == 0) & np.isin(ds[te], ["asph", "asv5"])
        if u.any():
            out.append(row(k, "**unseen systems vs held-out real (asph+asv5)**", y[te][u | realte], s[u | realte], grp[te][u | realte]))
            out.append(row(k, "unseen systems vs held-out real, simulated chain", y[te][u | realte], se[u | realte], grp[te][u | realte]))
        per[k] = (s, se)
    out += ["", "Per system, held-out + unseen clips: share called AI at 0.5 (clean / simulated chain)", "",
            "| System | split | n | before | after |", "|---|---|---|---|---|"]
    for g in sorted(set(gen[te])):
        m = gen[te] == g
        b, a = per["before (shipped)"], per[name]
        out.append(f"| {g} | {sp[te][m][0]} | {int(m.sum())} | {np.mean(b[0][m] > 0.5):.1%} / {np.mean(b[1][m] > 0.5):.1%} | "
                   f"{np.mean(a[0][m] > 0.5):.1%} / {np.mean(a[1][m] > 0.5):.1%} |")
    counts = {d: (int(((ds == d) & (y == 0)).sum()), int(((ds == d) & (y == 1)).sum())) for d in dict.fromkeys(ds)}
    out += ["", "Clips (real / AI) per source: " + ", ".join(f"{d} {r}/{a}" for d, (r, a) in counts.items()) +
            f". Train rows {len(tr)} (+ the same in enhanced copies; itw and ASVspoof 5 spoofs subsampled to 30%; "
            f"+ {len(L)} real-chain rows), dev {len(dv)}, test+unseen {len(te)}."]
    h, th = models[name]
    ck = {"config": {"layers": 25, "dim": 1024, "hidden": 256, "drop": 0.3}, "state": h.state_dict(), "encoder": V.ENCODER,
          "revision": V.REVISION, "trained_on": "round 3: " + name, "threshold": th}
    torch.save(ck, os.path.join(V.MODELS, "voice_head_r3.pt"))
    open(os.path.join(R3, "report_r3.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    cmd = sys.argv[1]
    if cmd == "extract":
        extract(sys.argv[2:] or None)
        extract_loopback()
    elif cmd == "extract_loopback":
        extract_loopback()
    else:
        main_train()
