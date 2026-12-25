"""Round 4 of the voice head + a check of the whole app path (windows, early decision, verdict bands).
Authorised by Rushi in chat on 2026-12-25 ("The model needs video and audio training instead, because it is giving
wrong readings"; "dont ask me anything, just do it"); this does not touch DATASET_APPROVED.txt.
Data: round 3 features (tools/train_voice_r3.py) + tools/fetch_voice_r4.py (licences there).

App path (livelens.decide_early): back-to-back 4.0 s loopback recordings at 48 kHz -> voice.to_mono16k -> score_voice
(silent if RMS < 1e-3; one 4 s window) -> settle(lo, hi, kmin, kmax=5) -> mean -> scoring.verdict (0.4 / 0.6 bands).
'streams' rebuilds exactly that from the real loopback recordings: the clips of one source video / speaker and label
are joined in recording order (as if the video plays on), cut into 4.0 s pieces, and a Check is started at every
piece that leaves a full 5-piece listen (or at the start of a shorter stream). Enhancement presets are applied per
clip at 48 kHz, as in round 3.

  python -I tools/train_voice_r4.py streams    # embeddings of the app-path windows (GPU, small)
  python -I tools/train_voice_r4.py extract    # new sources: clean + one enhance() copy each (GPU)
  python -I tools/train_voice_r4.py train      # candidates, choice on DEV, before / after report -> voice_head_r4.pt
"""
import glob
import io
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.enhance_chain import PRESETS, enhance  # noqa: E402

if __name__ != "__mp_main__":  # chain workers re-import this file: keep torch out of them (RAM is short)
    import torch

    import tools.train_voice_r3 as R3
    import voice_ssl as V
    from livelens import CAP, EARLY, settle
    from metrics import eer
    from scoring import verdict
    from tools.train_voice import FEAT, FEAT_AUG, ROOT, predict, split_of
    from voice import to_mono16k

R4 = r"D:\Downloads\LiveLens_app_v2\train_data\voice_r4"
RAW, FE = os.path.join(R4, "raw"), os.path.join(R4, "features")
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "voice_training.md")
UNSEEN = {"f5mg", "el2", "fleurs"}  # whole sources never trained on: F5-TTS + MaskGCT, ElevenLabs v2, FLEURS real speech
LB_TEST = ("loopback_test_clean_noenh", "loopback_test2_clean_noenh")


# ---------------------------------------------------------------- new sources: (meta, samples, sr)

def _rows(key, cols=None):
    import pyarrow.parquet as pq

    for f in sorted(glob.glob(os.path.join(RAW, key, "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=cols):
            yield from b.to_pylist()


def _audio(r):
    return sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")


def gpt4o_rows():  # no voice column: grouped by the spoken text (each text is read with several emotions)
    for r in _rows("gpt4o"):
        x, sr = _audio(r)
        yield {"ds": "gpt4o", "id": str(r["id"]), "y": 1, "group": r["prompt"][:80], "gen": "openai-gpt-4o-mini-tts"}, x, sr


def cosy_rows():
    for r in _rows("cosy"):
        x, sr = _audio(r)
        yield {"ds": "cosy", "id": r["id"], "y": 1, "group": r["prompt"][:80], "gen": "cosyvoice-clone"}, x, sr


def kokoro_rows():
    for r in _rows("kokoro"):
        x, sr = _audio(r)
        yield {"ds": "kokoro", "id": f"{r['record_id']}-{r['chunk_index']}", "y": 1, "group": str(r["voice"]),
               "gen": "kokoro-82m"}, x, sr


def hailuo_rows():
    for r in _rows("hailuo"):
        x, sr = _audio(r)
        yield {"ds": "hailuo", "id": r["audio"]["path"], "y": 1, "group": str(r["voice"]), "gen": "hailuo"}, x, sr


def el2_rows():
    for r in _rows("el2"):
        x, sr = _audio(r)
        yield {"ds": "el2", "id": r["audio"]["path"], "y": 1, "group": r["audio"]["path"], "gen": "elevenlabs-multilingual-v2"}, x, sr


def lsother_rows():  # split key = Asphalon's LibriSpeech speaker key, so a speaker lands in one split in both sets
    for r in _rows("lsother"):
        x, sr = _audio(r)
        yield {"ds": "lsother", "id": r["id"], "y": 0, "group": str(r["speaker_id"]), "gen": "librispeech-other",
               "splitkey": f"asph:ls:{r['speaker_id']}"}, x, sr


def fleurs_rows():  # no speaker id in FLEURS: test only (UNSEEN), so no speaker can leak into training
    for f in sorted(glob.glob(os.path.join(RAW, "fleurs", "*.wav"))):
        try:
            x, sr = sf.read(f, dtype="float32")
        except Exception:  # the stream was stopped mid-file
            continue
        yield {"ds": "fleurs", "id": os.path.basename(f), "y": 0, "group": os.path.basename(f), "gen": "fleurs-real"}, x, sr


def ami_rows():
    for r in _rows("ami"):
        x, sr = _audio(r)
        yield {"ds": "ami", "id": r["audio_id"], "y": 0, "group": str(r["speaker_id"]), "gen": "ami-meeting-real"}, x, sr


SOURCES = {"gpt4o": gpt4o_rows, "cosy": cosy_rows, "kokoro": kokoro_rows, "hailuo": hailuo_rows, "el2": el2_rows,
           "lsother": lsother_rows, "ami": ami_rows, "fleurs": fleurs_rows}


def extract(names=None):
    """Same per-source files as round 3 (first 4 s window, clean + one seeded enhance() copy), into voice_r4/features."""
    R3.FE, R3.SOURCES = FE, SOURCES  # reuse round 3's extractor as is, pointed at the new sources and folder
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(6) as pool:
        R3._extract(pool, [n for n in (names or SOURCES) if glob.glob(os.path.join(RAW, n, "*.*"))], 16)


# ---------------------------------------------------------------- app-path streams from the real loopback recordings

def build_streams(name, preset=None, seed=0, only=None):
    """[(y, stream id, [16 kHz 4.0 s pieces], [silent?])] in recording order; only: set of stream ids to keep."""
    d = os.path.join(ROOT, name)
    rng, by = np.random.default_rng(seed), {}
    for c in json.load(open(os.path.join(d, "meta.json")))["clips"]:
        sid = f"{c['ds']}:{c['group']}|{c['y']}"
        if only is not None and sid not in only:
            continue
        x, sr = sf.read(os.path.join(d, c["file"]), dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        if preset is not None:
            x = enhance(x, rng, sr, None if preset == "random" else preset)
        by.setdefault(sid, (c["y"], sr, []))[2].append(x)
    out = []
    for sid, (y, sr, xs) in by.items():
        x = to_mono16k(np.concatenate(xs), sr)  # audio_capture.record: 48 kHz, then this resampler
        w = [x[i:i + V.WIN] for i in range(0, len(x) - V.WIN + 1, V.WIN)]
        out.append((y, sid, w, [float(np.sqrt(np.mean(p ** 2))) < 1e-3 for p in w]))  # score_voice's silence check
    return out


def extract_streams():
    out = os.path.join(FE, "streams.npz")
    if os.path.exists(out):
        return
    os.makedirs(FE, exist_ok=True)
    sets = {}
    for name in LB_TEST:
        sets[f"{name}|clean"] = build_streams(name)
        for i, (k, p) in enumerate(PRESETS.items()):
            sets[f"{name}|{k}"] = build_streams(name, p, 100 + i)
    # real-chain DEV streams: the loopback_train groups round 3 kept out of training (same salted rule)
    lt = "loopback_train_clean_noenh"
    devs = {f"{c['ds']}:{c['group']}|{c['y']}" for c in json.load(open(os.path.join(ROOT, lt, "meta.json")))["clips"]
            if split_of(f"{c['ds']}:{c['group']}" + "#lbdev", test=0.0, dev=0.15) == "dev"}
    sets[f"{lt}|clean"] = build_streams(lt, only=devs)
    sets[f"{lt}|random"] = build_streams(lt, "random", 11, only=devs)
    arrs = {}
    for k, streams in sets.items():
        pieces = [p for _, _, w, _ in streams for p in w]
        X = np.concatenate([V.embed(pieces[i:i + 16]).numpy() for i in range(0, len(pieces), 16)])
        arrs[f"{k}#X"] = X
        arrs[f"{k}#sid"] = np.array([j for j, (_, _, w, _) in enumerate(streams) for _ in w])
        arrs[f"{k}#y"] = np.array([s[0] for s in streams])
        arrs[f"{k}#silent"] = np.array([q for s in streams for q in s[3]])
        arrs[f"{k}#name"] = np.array([s[1] for s in streams])
        print(k, len(streams), "streams", len(pieces), "pieces", flush=True)
    np.savez(out, **arrs)


def load_streams():
    z = np.load(os.path.join(FE, "streams.npz"))
    return {k: {f: z[f"{k}#{f}"] for f in ("X", "sid", "y", "silent", "name")} for k in sorted({f.split("#")[0] for f in z.files})}


def stream_scores(S, h):
    """[(y, [p or None per piece])] for one set with head h (app scale)."""
    p = predict(h, S["X"])
    return [(int(y), [None if S["silent"][i] else float(p[i]) for i in np.flatnonzero(S["sid"] == j)])
            for j, y in enumerate(S["y"])]


def checks(streams, rule, cap=None):
    """Every Check as livelens.decide_early runs it (voice mode). Returns list of (y, verdict or None, pieces used)."""
    lo, hi, kmin = rule
    cap = cap or CAP["voice"]
    out = []
    for y, s in streams:
        for k in range(max(1, len(s) - cap + 1)):
            heard, used = [], 0
            for p in s[k:k + cap]:
                used += 1
                if p is not None:
                    heard.append(p)
                    if settle(heard, lo, hi, kmin, kmax=cap) is not None:
                        break
            out.append((y, verdict(sum(heard) / len(heard)) if heard else None, used))
    return out


def check_stats(c):
    """(n, real shown Likely AI, AI shown Likely human, Uncertain, pieces used); shares of checks with a score."""
    c = [t for t in c if t[1] is not None]
    real, ai = [v for y, v, _ in c if y == 0], [v for y, v, _ in c if y == 1]
    share = lambda xs, v: float(np.mean([x == v for x in xs])) if xs else float("nan")
    unc = float(np.mean([v == "Uncertain" for _, v, _ in c])) if c else float("nan")
    return len(c), share(real, "Likely AI"), share(ai, "Likely human"), unc, float(np.mean([u for *_, u in c])) if c else 0.0


def cost(st):
    """Wrong readings, both kinds weighted equally; an Uncertain counts a quarter (no answer, but not a wrong one)."""
    _, fp, fn, unc, _ = st
    return fp + fn + 0.25 * unc


# ---------------------------------------------------------------- data, training, report

def load_parts():
    """meta, clean parts, enhanced parts over round 3 + round 4 sources (memory-mapped)."""
    meta, clean, enh = R3.load_all()
    for src in SOURCES:
        mp = os.path.join(FE, f"meta_{src}.json")
        if os.path.exists(mp):
            meta += json.load(open(mp))
            clean.append(np.load(os.path.join(FE, f"features_{src}.npy"), mmap_mode="r"))
            enh.append(np.load(os.path.join(FE, f"features_{src}_enh.npy"), mmap_mode="r"))
    return meta, clean, enh


def predict_rows(h, parts, idx, chunk=2048):
    return np.concatenate([predict(h, R3.take(parts, idx[i:i + chunk])) for i in range(0, len(idx), chunk)]) if len(idx) else np.zeros(0)


def pseudo_streams(s, y, grp, cap=20):
    """DEV 'listening on' proxy from single clips: one stream per group and label, its clips in order (<= cap)."""
    by = {}
    for i, (g, l) in enumerate(zip(grp, y)):
        by.setdefault((g, l), []).append(float(s[i]))
    return [(int(l), v[:cap]) for (g, l), v in by.items()]


RULES = [(lo, hi, k) for lo in (0.1, 0.15, 0.2, 0.3) for hi in (0.6, 0.7, 0.8, 0.9) for k in (1, 2, 3)]


TH = [round(t, 2) for t in np.arange(0.25, 0.751, 0.05)]  # head threshold on DEV (moved to 0.5 for the app's bands)


def shift_streams(streams, th):
    return [(y, [None if p is None else float(R3.shifted(np.float64(p), th)) for p in s]) for y, s in streams]


def tune(dev_streams, ths, base_fp):
    """(threshold, rule, DEV stats): fewest wrong readings on DEV; among those within 0.5 points of the best, the
    fewest 4 s pieces, then the threshold nearest 0.5. Never more real voices shown 'Likely AI' on DEV than base_fp."""
    res = []
    for th in ths:
        st = [shift_streams(s, th) for s in dev_streams]
        for r in RULES:
            v = check_stats([t for s in st for t in checks(s, r)])
            if v[1] <= base_fp + 1e-9:
                res.append((th, r, v))
    best = min(cost(v) for *_, v in res)
    return min((t for t in res if cost(t[2]) <= best + 0.005), key=lambda t: (t[2][4], abs(t[0] - 0.5)))


def main_train(weights=(2, 4)):
    meta, clean, enh = load_parts()
    lb = R3.load_loopback()
    y = np.array([m["y"] for m in meta])
    ds = np.array([m["ds"] for m in meta])
    gen = np.array([m["gen"] for m in meta])
    grp = np.array([m.get("splitkey", m["ds"] + ":" + m["group"]) for m in meta])
    sp = np.array(["unseen" if d in UNSEEN | R3.UNSEEN else split_of(g) for d, g in zip(ds, grp)])
    rng = np.random.default_rng(0)
    big = (ds == "itw") | ((ds == "asv5") & (y == 1))
    keep = (rng.random(len(y)) < 0.3) | ~big  # as round 3; the rest of itw / ASVspoof 5 spoofs is a candidate below
    # DEV is not subsampled (round 3 did): with 30% of itw, DEV preferred a head that missed more held-out itw fakes
    tr, dv = np.flatnonzero(keep & (sp == "train")), np.flatnonzero(sp == "dev")
    extra = np.flatnonzero(~keep & (sp == "train"))
    Xdv, ydv = np.concatenate([R3.take(clean, dv), R3.take(enh, dv)]), np.concatenate([y[dv], y[dv]])

    lt = "loopback_train_clean_noenh"
    lbg = lb[f"{lt}|clean"][2]
    lb_dev = np.array([split_of(g + "#lbdev", test=0.0, dev=0.15) == "dev" for g in lbg])
    lbX = {t: lb[f"{lt}|{t}"][0] for t in ("clean", "enh1", "enh2")}
    lby = lb[f"{lt}|clean"][1]
    rcX, rcy = np.concatenate([lbX["clean"][lb_dev], lbX["enh1"][lb_dev]]), np.concatenate([lby[lb_dev]] * 2)
    L = np.concatenate([lbX[t][~lb_dev] for t in ("clean", "enh1", "enh2")])
    Ly = np.concatenate([lby[~lb_dev]] * 3)
    old = tr[(tr < len(clean[0])) & (ds[tr] == "gary")]
    W = max(weights)
    # every candidate's training rows are a prefix of one GPU tensor: kept rows, real-chain x W, then the extra rows
    full = torch.cuda.mem_get_info()[0] > (2 * len(tr) + len(old) + W * len(L) + 2 * len(extra)) * L[0].nbytes * 1.3
    if not full:
        extra = extra[:0]
        print("not enough free GPU memory for the full-data candidate: skipped", flush=True)
    Xt = torch.empty((2 * len(tr) + len(old) + W * len(L) + 2 * len(extra),) + L.shape[1:], dtype=torch.float16, device=V.device())
    o = 0
    for parts, idx in ((clean, tr), (enh, tr), ([np.load(FEAT_AUG, mmap_mode="r")], old)):
        o = R3.gpu_fill(parts, idx, Xt, o)
    B = o
    for i in range(W):
        Xt[B + i * len(L):B + (i + 1) * len(L)] = torch.from_numpy(L).to(Xt.device)
    for parts in (clean, enh):
        R3.gpu_fill(parts, extra, Xt, B + W * len(L) + (len(extra) if parts is enh else 0))
    yt = np.concatenate([y[tr], y[tr], y[old]] + [Ly] * W + [y[extra], y[extra]])
    runs = [(f"r4 (real-chain x{w})", B + w * len(L)) for w in weights]
    if len(extra):
        runs.append((f"r4 (real-chain x{W}, all itw + ASVspoof 5 spoofs)", len(yt)))

    V._head = None
    ck = torch.load(V.HEAD, map_location="cpu")  # the shipped file itself, not a 'Wrong?' refit
    before = V.Head(**ck["config"])
    before.load_state_dict(ck["state"])
    before.mlp[-1].bias.data -= float(np.log(ck.get("threshold", 0.5) / (1 - ck.get("threshold", 0.5))))
    models, dev_eer = {"before (round 3, shipped)": (before.eval(), 0.5)}, {}
    for cname, n in runs:
        h, _ = R3.train_head_gpu(Xt[:n], yt[:n], Xdv, ydv)
        sd = predict(h, rcX)
        th = float(min([t for t in np.arange(0.5, 0.999, 0.005) if np.mean(sd[rcy == 0] > t) <= 0.05], default=0.995))
        models[cname] = (h, th)
        dev_eer[cname] = eer(ydv, predict(h, Xdv))
        print(cname, "dev EER", dev_eer[cname], "threshold", th, flush=True)
        torch.cuda.empty_cache()
    del Xt
    torch.cuda.empty_cache()

    def app(h, th):  # a head on the app's scale (threshold moved to 0.5, as voice_ssl.head() does)
        g = V.Head()
        g.load_state_dict(h.state_dict())
        g.mlp[-1].bias.data -= float(np.log(th / (1 - th)))
        return g.eval()

    S = load_streams()
    dev_keys = [k for k in S if k.startswith(lt)]
    BEFORE = "before (round 3, shipped)"
    dev_raw = {}  # DEV 'listening on' streams per head (raw scale): real-chain dev streams + dev clips by group
    for k, (h, _) in models.items():
        sdv = predict(h, Xdv)
        dev_raw[k] = [stream_scores(S[d], h) for d in dev_keys] + \
            [pseudo_streams(sdv[:len(dv)], y[dv], grp[dv]), pseudo_streams(sdv[len(dv):], y[dv], grp[dv])]
    rule_old = tuple(EARLY["voice"])
    base = check_stats([t for s in dev_raw[BEFORE] for t in checks(s, rule_old)])
    tuned = {k: tune(dev_raw[k], [0.5] if k == BEFORE else TH, base[1]) for k in models}
    for k, (th, r, v) in tuned.items():
        print(k, "DEV tuned", th, r, [round(q, 4) for q in v], flush=True)
    cand = [k for k in models if k.startswith("r4")]
    name = min(cand, key=lambda k: (eer(rcy, predict(models[k][0], rcX)) + dev_eer[k]) / 2 + cost(tuned[k][2]))
    for k in cand:
        models[k] = (models[k][0], tuned[k][0])
    heads = {k: app(h, th) if th != 0.5 else h for k, (h, th) in models.items()}
    rule_new, rule_before = tuned[name][1], tuned[BEFORE][1]
    dev_streams = {k: [shift_streams(s, models[k][1]) for s in v] for k, v in dev_raw.items()}

    te = np.flatnonzero((sp == "test") | (sp == "unseen"))
    out = ["", "## Round 4 (2026-12-25): the whole app path, more TTS systems, more varied real speech", "",
           "Asked for by Rushi on 2026-12-25 (\"The model needs video and audio training instead, because it is giving wrong "
           "readings\"). Code: `tools/train_voice_r4.py`, data: `tools/fetch_voice_r4.py`. Nothing was recorded or played "
           "on the user's PC. Same features, splits, enhancement chain and report code as round 3; 'before' is the shipped "
           "round-3 head scored by this same code. Unseen (never trained on, whole sources): F5-TTS + MaskGCT, ElevenLabs "
           "multilingual v2, FLEURS real speech.", "",
           f"Choice on DEV only: (real-chain dev EER + ordinary dev EER) / 2 + app-path wrong readings on DEV streams at "
           f"each head's own DEV-tuned threshold and early-decision rule: **{name}** (" +
           ", ".join(f"{k}: {eer(rcy, predict(heads[k], rcX)):.1%} / {dev_eer[k]:.1%} / {cost(tuned[k][2]):.1%}" for k in cand) +
           "). Thresholds (on DEV, then moved to 0.5 for the app): " + ", ".join(f"{k} {th:.3f}" for k, (_, th) in models.items()) +
           ". DEV-tuned rule per head: " + ", ".join(f"{k} {tuned[k][1]}" for k in models) + ".", ""]
    # ---- app path
    out += ["### The app path: one Check = back-to-back 4 s recordings, early decision, verdict bands", "",
            "Checks started at every 4 s piece of the real loopback streams (see the script header). 'real -> Likely AI' and "
            "'AI -> Likely human' are wrong readings; 'Uncertain' is no answer. Early-decision rule (lo, hi, kmin) of "
            f"`livelens.EARLY['voice']`: now {rule_old}; chosen on DEV for the shipped head: {rule_before}, for the new head: "
            f"{rule_new} (fewest wrong readings, Uncertain counted a quarter, never more real voices called AI on DEV than "
            "now; then fewest pieces). The threshold was tuned together with the rule.", "",
            "| Head | Rule | Set | checks | real -> Likely AI | AI -> Likely human | Uncertain | 4 s pieces used |",
            "|---|---|---|---|---|---|---|---|"]
    for k in (BEFORE, name):
        for rule in dict.fromkeys([rule_old, rule_before, rule_new]):
            for sk in [s for s in S if not s.startswith(lt)] + ["DEV streams"]:
                if sk == "DEV streams":
                    c = [t for s in dev_streams[k] for t in checks(s, rule)]
                else:
                    c = checks(stream_scores(S[sk], heads[k]), rule)
                n, fp, fn, unc, used = check_stats(c)
                nm, pre = sk.split("|") if "|" in sk else (sk, "clean")
                label = ("TEST" if "test_" in nm else "TEST 2" if "test2" in nm else nm) + ("" if pre == "clean" else f", {pre}")
                out.append(f"| {k} | {rule} | {label} | {n} | {fp:.1%} | {fn:.1%} | {unc:.1%} | {used:.2f} |")
    # ---- clip-level tables (round 3's code)
    out += ["", "### Per clip (first 4 s window), as round 3 reported", "",
            "| Model | Test set | n | AUC [95% CI, by group] | EER | FPR 0.5 | FPR 0.6 (Likely AI) | FNR 0.5 |",
            "|---|---|---|---|---|---|---|---|"]
    per = {}
    for k in ("before (round 3, shipped)", name):
        h = heads[k]
        s, se = predict_rows(h, clean, te), predict_rows(h, enh, te)
        for t in ("clean", *PRESETS):
            for nm in LB_TEST:
                X, yy, gg = lb[f"{nm}|{t}"]
                label = ("**real loopback " + ("TEST" if "test_" in nm else "TEST 2") + "**") + ("" if t == "clean" else f", {t}")
                out.append(R3.row(k, label, yy, predict(h, X), gg))
        for d in dict.fromkeys(ds[te]):
            m = ds[te] == d
            tag = "unseen" if sp[te][m][0] == "unseen" else "held-out"
            out.append(R3.row(k, f"{tag} {d}", y[te][m], s[m], grp[te][m]))
            out.append(R3.row(k, f"{tag} {d}, simulated chain", y[te][m], se[m], grp[te][m]))
        realte = (y[te] == 0) & (sp[te] == "test")
        u = (sp[te] == "unseen") & (y[te] == 1)
        out.append(R3.row(k, "**unseen AI systems vs all held-out real**", y[te][u | realte], s[u | realte], grp[te][u | realte]))
        out.append(R3.row(k, "unseen AI systems vs all held-out real, simulated chain", y[te][u | realte], se[u | realte], grp[te][u | realte]))
        allr = y[te] == 0
        out.append(R3.row(k, "**all held-out + unseen real voices (Likely AI share)**", y[te][allr], s[allr], grp[te][allr]))
        out.append(R3.row(k, "all held-out + unseen real voices, simulated chain", y[te][allr], se[allr], grp[te][allr]))
        per[k] = (s, se)
    out += ["", "Per system, held-out + unseen clips: share called AI at 0.5 (clean / simulated chain)", "",
            "| System | split | n | before | after |", "|---|---|---|---|---|"]
    for g in sorted(set(gen[te])):
        m = gen[te] == g
        b, a = per["before (round 3, shipped)"], per[name]
        out.append(f"| {g} | {sp[te][m][0]} | {int(m.sum())} | {np.mean(b[0][m] > 0.5):.1%} / {np.mean(b[1][m] > 0.5):.1%} | "
                   f"{np.mean(a[0][m] > 0.5):.1%} / {np.mean(a[1][m] > 0.5):.1%} |")
    counts = {d: (int(((ds == d) & (y == 0)).sum()), int(((ds == d) & (y == 1)).sum())) for d in dict.fromkeys(ds)}
    out += ["", "Clips (real / AI) per source: " + ", ".join(f"{d} {r}/{a}" for d, (r, a) in counts.items()) +
            f". Train rows {len(tr)} (+ the same in enhanced copies; + {len(L)} real-chain rows), dev {len(dv)}, "
            f"test+unseen {len(te)}.",
            "", "DEV app-path stats per rule (chosen head; n, real -> Likely AI, AI -> Likely human, Uncertain, pieces): " +
            "; ".join(f"{k}: {v[1]:.1%} / {v[2]:.1%} / {v[3]:.1%} / {v[4]:.2f}" for k, (_, _, v) in tuned.items())]
    h, th = models[name]
    ck = {"config": {"layers": 25, "dim": 1024, "hidden": 256, "drop": 0.3}, "state": h.state_dict(), "encoder": V.ENCODER,
          "revision": V.REVISION, "trained_on": "round 4: " + name, "threshold": th}
    torch.save(ck, os.path.join(V.MODELS, "voice_head_r4.pt"))
    json.dump({"name": name, "threshold": th, "rule_old": rule_old, "rule_new": rule_new, "rule_before": rule_before}, open(os.path.join(R4, "choice_r4.json"), "w"))
    open(os.path.join(R4, "report_r4.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


def manifests():
    """Per-clip source lists (no audio) for dataset_manifests/voice_r4."""
    dst = r"D:\Downloads\LiveLens_app_v2\dataset_manifests\voice_r4"
    os.makedirs(dst, exist_ok=True)
    import shutil

    for f in glob.glob(os.path.join(FE, "meta_*.json")):
        shutil.copy(f, dst)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    # the 1.2 GB encoder is git-ignored: a worktree uses the main checkout's copy (read only) instead of a new download
    if not os.path.exists(os.path.join(V.FULL, "config.json")):
        V.LOCAL = V.FULL = os.environ.get("LIVELENS_ENCODER", r"D:\Downloads\LiveLens_app_v2\ll\models\wav2vec2-xls-r-300m")
    cmd = sys.argv[1]
    if cmd == "streams":
        extract_streams()
    elif cmd == "extract":
        extract(sys.argv[2:] or None)
    elif cmd == "manifests":
        manifests()
    else:
        main_train()
