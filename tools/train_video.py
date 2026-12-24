"""Train and test the video-frame head (frame_ssl.py) on GenVideo (sshaiton/GenVideo-50k-shard, MIT): shuffled real
videos and videos from many text/image-to-video generators, labelled with the generator.
Authorised by Rushi in chat on 2026-12-22 ("train, test from the internet"); does not touch DATASET_APPROVED.txt.

  python tools/train_video.py extract   # CLIP features of 4 frames per video, original + screen-captured look
  python tools/train_video.py train     # experiments + report, saves models/frame_head.pt
Round 3: authorised by Rushi in chat on 2026-12-24 ("the video and audios are not soo accurate train it first");
data from tools/fetch_video_r3.py.
  python -I tools/train_video.py extract_r3   # 4 frames per round-3 clip x (as captured, screen look, player look)
  python tools/train_video.py train_r3        # before/after on the same tests, saves models/frame_head_r3.pt
"""
import glob
import json
import os
import random
import sys
import tarfile

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import frame_ssl as F  # noqa: E402
from metrics import auc, eer  # noqa: E402
from tools.train_voice import split_of  # noqa: E402

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data"
FEAT, META = os.path.join(ROOT, "video_features.npy"), os.path.join(ROOT, "video_meta.json")
TMP = os.path.join(ROOT, "tmp_clip.mp4")
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "video_training.md")
FRAMES = 4


def frames(path, n=FRAMES):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n) if total else k)
        ok, f = cap.read()
        if ok:
            out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


def early_frames(path, n=FRAMES, step=15, start=0):
    """n frames from the first ~2 s, read sequentially: far cheaper than seeking in long high-resolution videos."""
    cap, out, i = cv2.VideoCapture(path), [], 0
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i >= start and (i - start) % step == 0:
            out.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        i += 1
    cap.release()
    return out


def videos():
    for shard in sorted(glob.glob(os.path.join(ROOT, "genvideo", "dataset_shard_*.tar"))):
        with tarfile.open(shard) as tar:
            pending = {}
            for m in tar:
                if not m.isfile():
                    continue
                key, ext = m.name.rsplit(".", 1)
                pending.setdefault(key, {})[ext] = tar.extractfile(m).read()
                if {"json", "mp4"} <= pending[key].keys():
                    d = pending.pop(key)
                    yield json.loads(d["json"]), d["mp4"]


def extract():
    rng = random.Random(42)
    feats, meta = [], []
    for i, (info, mp4) in enumerate(videos()):
        open(TMP, "wb").write(mp4)
        fr = frames(TMP)
        if not fr:
            continue
        vid = os.path.basename(info["filename"]).rsplit(".", 1)[0]
        imgs = fr + [F.screen_like(f, side=rng.choice([360, 480, 720]), quality=rng.randint(50, 90)) for f in fr]
        feats.append(F.embed(imgs).numpy())
        for j in range(len(imgs)):
            meta.append({"vid": vid, "y": int(info["is_ai_generated"]), "gen": info["generator"],
                         "view": "orig" if j < len(fr) else "screen"})
        if i % 200 == 0:
            print(i, info["generator"], flush=True)
    os.remove(TMP)
    np.save(FEAT, np.concatenate(feats))
    json.dump(meta, open(META, "w"))
    print("features", np.load(FEAT, mmap_mode="r").shape)


def train_head(X, y, Xd, yd, epochs=30, lr=1e-3, wd=1e-2, seed=0):
    torch.manual_seed(seed)
    dev = F.device()
    h = F.Head().to(dev)
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.from_numpy(X).to(dev), torch.from_numpy(y.astype(np.float32)).to(dev)
    pos_w = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), device=dev)
    best, state = 9.0, None
    for _ in range(epochs):
        h.train()
        for idx in torch.randperm(len(Xt), device=dev).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(h(Xt[idx]), yt[idx], pos_weight=pos_w)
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


def per_video(mask, s, vid, y):
    """Video score = mean of its frame scores."""
    keys = sorted(set(vid[mask]))
    idx = {k: i for i, k in enumerate(keys)}
    tot, cnt, lab = np.zeros(len(keys)), np.zeros(len(keys)), np.zeros(len(keys), int)
    for v, p, t in zip(vid[mask], s[mask], y[mask]):
        tot[idx[v]] += p
        cnt[idx[v]] += 1
        lab[idx[v]] = t
    return lab, tot / cnt


def row(name, y, s):
    e = eer(y, s)
    return (f"| {name} | {len(y)} ({int(y.sum())} AI) | {auc(y, s):.3f} | {e:.1%} | {np.mean(s[y == 0] > 0.5):.1%} | "
            f"{np.mean(s[y == 1] <= 0.5):.1%} |")


GB_FEAT, GB_META = os.path.join(ROOT, "gb_features.npy"), os.path.join(ROOT, "gb_meta.json")


def extract_genbuster():
    """l8cv/GenBuster-Bench (MIT): <subset>/<real|fake>/[generator/]*.mp4 with subset id / ood / wild."""
    rng = random.Random(43)
    feats, meta = [], []
    paths = sorted(glob.glob(os.path.join(ROOT, "genbuster", "**", "*.mp4"), recursive=True))
    for i, p in enumerate(paths):
        parts = os.path.relpath(p, os.path.join(ROOT, "genbuster")).replace("\\", "/").split("/")
        k = next((j for j, q in enumerate(parts) if q in ("real", "fake")), None)
        if k is None or k == 0:
            continue
        fr = early_frames(p)
        if not fr:
            continue
        gen = "real" if parts[k] == "real" else (parts[k + 1] if k + 2 < len(parts) else "unknown")
        imgs = fr + [F.screen_like(f, side=rng.choice([360, 480, 720]), quality=rng.randint(50, 90)) for f in fr]
        feats.append(F.embed(imgs).numpy())
        for j in range(len(imgs)):
            meta.append({"vid": "gb:" + "/".join(parts), "y": int(parts[k] == "fake"), "gen": gen, "subset": parts[k - 1],
                         "view": "orig" if j < len(fr) else "screen"})
        if i % 200 == 0:
            print("gb", i, len(paths), parts[k - 1], gen, flush=True)
    np.save(GB_FEAT, np.concatenate(feats))
    json.dump(meta, open(GB_META, "w"))
    print("gb features", np.load(GB_FEAT, mmap_mode="r").shape)


NEW_FEAT, NEW_META = os.path.join(ROOT, "new_video_features.npy"), os.path.join(ROOT, "new_video_meta.json")
UNSEEN = ("veo", "sora", "kling")  # generator families kept out of training entirely: test only


def extract_new():
    """Round 2 (tools/fetch_new_av.py): Rapidata text-to-video outputs (model in the file name) and AIGVDBench real
    videos; 4 early frames each + screen-look copies, like GenBuster."""
    from tools.fetch_new_av import model_of

    rng = random.Random(44)
    items = []
    for p in sorted(q for q in glob.glob(os.path.join(ROOT, "rapidata", "pool", "*.mp4")) if not q.endswith(".part.mp4")):
        gen, prompt = model_of(os.path.basename(p))
        items.append((p, 1, gen, "rd:" + prompt))  # one prompt's videos from every model share a split
    for p in sorted(glob.glob(os.path.join(ROOT, "aigvd_real", "*.mp4"))):  # not index.json or *.part
        items.append((p, 0, "real", "aigvd:" + os.path.basename(p)))
    feats, meta = [], []
    for i, (p, y, gen, group) in enumerate(items):
        fr = early_frames(p)
        if not fr:
            continue
        imgs = fr + [F.screen_like(f, side=rng.choice([360, 480, 720]), quality=rng.randint(50, 90)) for f in fr]
        feats.append(F.embed(imgs).numpy())
        sp = "unseen" if gen.startswith(UNSEEN) else split_of(group)
        for j in range(len(imgs)):
            meta.append({"vid": "new:" + os.path.relpath(p, ROOT).replace("\\", "/"), "y": y, "gen": gen,
                         "subset": "rapidata" if y else "aigvd", "split": sp, "view": "orig" if j < len(fr) else "screen"})
        if i % 200 == 0:
            print("new", i, len(items), gen, flush=True)
    np.save(NEW_FEAT, np.concatenate(feats))
    json.dump(meta, open(NEW_META, "w"))
    print("new features", np.load(NEW_FEAT, mmap_mode="r").shape)


def main_train():
    X, meta = np.load(FEAT), json.load(open(META))
    for m_ in meta:
        m_["subset"] = "genvideo"
    if os.path.exists(GB_FEAT):
        X, meta = np.concatenate([X, np.load(GB_FEAT)]), meta + json.load(open(GB_META))
    if os.path.exists(NEW_FEAT):
        X, meta = np.concatenate([X, np.load(NEW_FEAT)]), meta + json.load(open(NEW_META))
    y = np.array([m["y"] for m in meta])
    vid = np.array([m["vid"] for m in meta])
    gen = np.array([m["gen"] for m in meta])
    view = np.array([m["view"] for m in meta])
    sub = np.array([m["subset"] for m in meta])
    sp = np.array([split_of("genvideo:" + v) for v in vid], dtype="U8")  # room for "unseen"
    sp[np.isin(sub, ["ood", "wild"])] = "ood"  # modern generators: never trained on, never used to choose
    new = np.isin(sub, ["rapidata", "aigvd"])
    sp[new] = [m.get("split") for m, k in zip(meta, new) if k]  # round 2: own splits; Veo / Sora / Kling = "unseen"
    gv, gb = sub == "genvideo", np.isin(sub, ["id", "ood", "wild"])
    out = ["# Video-frame detector training report", "",
           f"Frozen CLIP ViT-L/14 ({F.REVISION[:8]}) + trained head (`frame_ssl.py`). {FRAMES} frames per video, each also as a "
           "'screen-captured' copy (downscaled to 360-720 px, JPEG q50-90). Video score = mean of its frame scores; the app "
           "scores one frame per check, so frame-level rows are the app's number. GenBuster frames come from the first ~2 s "
           "(sequential read, for speed). Splits are video-disjoint. "
           "GenBuster-Bench 'ood' + 'wild' (modern generators) are test-only. Threshold 0.5 for FPR/FNR.", "",
           "Videos per generator: " + ", ".join(f"{g} {len(set(vid[gen == g]))}" for g in sorted(set(gen))), "",
           "| Model | Test set | n | AUC | EER | FPR (real called AI) | FNR (AI missed) |", "|---|---|---|---|---|---|---|"]
    models = {"GenVideo only": train_head(X[gv & (sp == "train")], y[gv & (sp == "train")], X[sp == "dev"], y[sp == "dev"])}
    if gb.any():
        k = (sp == "train") & ~new
        models["GenVideo + GenBuster-id"] = train_head(X[k], y[k], X[sp == "dev"], y[sp == "dev"])
    if new.any():  # round 2: + Rapidata generators (not Veo / Sora / Kling) + AIGVDBench real
        models["+ round 2 (Rapidata, AIGVDBench real)"] = train_head(X[sp == "train"], y[sp == "train"], X[sp == "dev"], y[sp == "dev"])
    scr = view == "screen"
    for name, (h, dev_eer) in models.items():
        s = predict(h, X)
        te = gv & (sp == "test")
        out.append(f"| {name} | " + row("GenVideo held-out videos (screen look)", *per_video(te & scr, s, vid, y))[2:])
        out.append(f"| {name} | " + row("GenVideo held-out single frames (screen look)", y[te & scr], s[te & scr])[2:])
        if gb.any():
            real_te = gb & (gen == "real") & (sp == "test")
            for subset in ("id", "ood", "wild"):
                m = scr & (real_te | ((sub == subset) & (y == 1) & (sp != "train") & (sp != "dev")))
                if (m & (y == 1)).any():
                    out.append(f"| {name} | " + row(f"GenBuster {subset} fakes vs held-out real (videos)", *per_video(m, s, vid, y))[2:])
        if new.any():
            real_new = (sub == "aigvd") & (sp == "test")
            m = scr & (real_new | ((sub == "rapidata") & (sp == "unseen")))
            out.append(f"| {name} | " + row("**unseen Veo / Sora / Kling vs held-out AIGVDBench real** (videos)", *per_video(m, s, vid, y))[2:])
            m = scr & (real_new | ((sub == "rapidata") & (sp == "test")))
            out.append(f"| {name} | " + row("Rapidata other generators, held-out prompts vs AIGVDBench real", *per_video(m, s, vid, y))[2:])
        out.append(f"| {name} | dev EER (frames) | | | {dev_eer:.1%} | | |")
    name = min(models, key=lambda k: models[k][1])  # chosen on dev, never on test
    h = models[name][0]
    s = predict(h, X)
    if gb.any():
        out += ["", f"## Shipped model ({name}): modern generators never seen in training (screen look, share caught at 0.5)", "",
                "| Subset | Generator | videos | caught |", "|---|---|---|---|"]
        for subset in ("ood", "wild"):
            for g in sorted(set(gen[(sub == subset) & (y == 1)])):
                yy, ss = per_video((sub == subset) & (gen == g) & scr, s, vid, y)
                out.append(f"| {subset} | {g} | {len(yy)} | {np.mean(ss > 0.5):.1%} |")
        yy, ss = per_video(gb & (gen == "real") & (sp == "test") & scr, s, vid, y)
        out.append(f"| real | held-out GenBuster real | {len(yy)} | {np.mean(ss > 0.5):.1%} called AI |")
    if new.any():
        for g in sorted(set(gen[(sub == "rapidata") & (sp == "unseen")])):
            yy, ss = per_video((sub == "rapidata") & (gen == g) & scr, s, vid, y)
            out.append(f"| unseen (Rapidata) | {g} | {len(yy)} | {np.mean(ss > 0.5):.1%} |")
        yy, ss = per_video((sub == "aigvd") & (sp == "test") & scr, s, vid, y)
        out.append(f"| real | held-out AIGVDBench real | {len(yy)} | {np.mean(ss > 0.5):.1%} called AI |")
    lg = ["", "## Leave one generator out (GenVideo; trained without it; its videos + held-out real)", "",
          "| Unseen generator | AI videos | caught at 0.5 | AUC vs real |", "|---|---|---|---|"]
    for g in sorted(set(gen[gv]) - {"real"}):
        keep_tr, keep_dv = gv & (sp == "train") & (gen != g), gv & (sp == "dev") & (gen != g)
        hg, _ = train_head(X[keep_tr], y[keep_tr], X[keep_dv], y[keep_dv], epochs=15)
        sg = predict(hg, X)
        yy, ss = per_video(gv & ((gen == g) | ((gen == "real") & (sp == "test"))) & scr, sg, vid, y)
        lg.append(f"| {g} | {int(yy.sum())} | {np.mean(ss[yy == 1] > 0.5):.1%} | {auc(yy, ss):.3f} |")
    out += lg + ["", f"Shipped: **{name}** (lowest dev EER)."]
    torch.save({"config": {"dim": 768, "hidden": 256, "drop": 0.3}, "state": h.state_dict(),
                "encoder": F.ENCODER, "revision": F.REVISION, "trained_on": name}, F.HEAD)
    open(REPORT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


R3 = os.path.join(ROOT, "video_r3")
R3_FEAT, R3_META = os.path.join(ROOT, "video_r3_features.npy"), os.path.join(ROOT, "video_r3_meta.json")
R3_HEAD = os.path.join(F.MODELS, "frame_head_r3.pt")


def unseen(gen):
    """Veo / Sora / Kling families (any version, any source) are never trained on and never used to choose."""
    return any(f in gen.lower() for f in UNSEEN)


def player_like(img, rng):
    """A frame as the app grabs it off a video player: letterboxed to 16:9, translucent controls (progress bar, play
    icon, time code) and sometimes a title bar over it, then downscaled + JPEG'd like screen_like."""
    from PIL import ImageDraw

    img = img.convert("RGB")
    w, h = img.size
    W = max(w, int(h * 16 / 9))
    H = max(h, int(W * 9 / 16))
    can = Image.new("RGB", (W, H))
    can.paste(img, ((W - w) // 2, (H - h) // 2))
    d = ImageDraw.Draw(can, "RGBA")
    bar = max(8, int(H * rng.uniform(0.06, 0.12)))
    d.rectangle([0, H - bar, W, H], fill=(0, 0, 0, rng.randint(90, 180)))
    y0, t = H - bar + bar // 4, max(2, bar // 12)
    d.rectangle([W * 0.02, y0, W * 0.98, y0 + t], fill=(255, 255, 255, 90))
    d.rectangle([W * 0.02, y0, W * rng.uniform(0.05, 0.95), y0 + t], fill=rng.choice([(255, 0, 0), (0, 160, 255), (255, 255, 255)]) + (230,))
    s, x, yy = bar // 3, int(W * 0.03), H - bar // 2 + bar // 8
    d.polygon([(x, yy - s // 2), (x, yy + s // 2), (x + s, yy)], fill=(255, 255, 255, 230))
    for k in range(rng.randint(2, 5)):
        xx = int(W * (0.08 + 0.05 * k))
        d.rectangle([xx, yy - s // 4, xx + s, yy + s // 4], fill=(255, 255, 255, 200))
    if rng.random() < 0.5:
        d.rectangle([0, 0, W, int(H * 0.08)], fill=(0, 0, 0, rng.randint(60, 140)))
        d.rectangle([W * 0.03, H * 0.025, W * rng.uniform(0.2, 0.6), H * 0.05], fill=(255, 255, 255, 200))
    return F.screen_like(can, side=rng.choice([360, 480, 720, 1080]), quality=rng.randint(45, 90))


def r3_rows():
    """Round-3 manifest rows with a split. AIGVDBench clips of a YouTube video already used in round 2 take that
    video's round-2 split, so no video is in train on one side and test on the other."""
    from tools.fetch_video_r3 import yt_id

    old = {yt_id(os.path.basename(m["vid"]).split("__")[-1]): m["split"] for m in json.load(open(NEW_META)) if m["subset"] == "aigvd"}
    rows = []
    for src in ("aigvd", "rapidata", "archive"):
        p = os.path.join(R3, src, "manifest.jsonl")
        for r in (json.loads(l) for l in open(p, encoding="utf-8")) if os.path.exists(p) else ():
            if "real-footage" in r["gen"]:  # Physics-IQ's filmed reference clips sit among the physics benchmark's models
                r["y"], r["gen"] = 0, "real-physics-iq"
            g = r["group"]
            # physics benchmark: test only. Its scenes (lab set-ups, static shots) are near-identical for every model and
            # it has only 21 real clips, so training on it taught "physics scene = AI" (Physics-IQ real: 6/6 called AI)
            phys = r["gen"].startswith("phys-") or r["gen"] == "real-physics-iq"
            r["split"] = "phys" if phys else "unseen" if unseen(r["gen"]) else old.get(g[3:]) if g.startswith("yt:") and g[3:] in old else split_of(g)
            r["subset"] = "r3-" + src
            rows.append(r)
    return rows


def extract_r3():
    """4 frames per clip from frame 8 on (an image-to-video clip's frame 0 is its real input picture), 12 apart; each
    as captured, screen look and player look."""
    rng = random.Random(45)
    feats, meta = [], []
    rows = r3_rows()
    for i, r in enumerate(rows):
        p = os.path.join(R3, r["file"])
        fr = early_frames(p, step=12, start=8)
        if len(fr) < FRAMES:  # short clips (some generators make 16 frames)
            fr = max(fr, early_frames(p, step=3, start=4), key=len)
        if not fr:
            continue
        views = [("orig", f) for f in fr] + [("screen", F.screen_like(f, side=rng.choice([360, 480, 720]), quality=rng.randint(50, 90))) for f in fr]
        views += [("player", player_like(f, rng)) for f in fr]
        feats.append(F.embed([v for _, v in views]).numpy())
        for v, _ in views:
            meta.append({"vid": "r3:" + r["file"].replace("\\", "/"), "y": r["y"], "gen": r["gen"], "subset": r["subset"],
                         "split": r["split"], "view": v})
        if i % 200 == 0:
            print("r3", i, len(rows), r["gen"], flush=True)
    np.save(R3_FEAT, np.concatenate(feats))
    json.dump(meta, open(R3_META, "w"))
    print("r3 features", np.load(R3_FEAT, mmap_mode="r").shape)


def load_all():
    """Every feature set with its split: GenVideo / GenBuster as in main_train, round 2 + 3 from their meta."""
    X, meta = np.load(FEAT), json.load(open(META))
    for m_ in meta:
        m_["subset"] = "genvideo"
    for f, mf in ((GB_FEAT, GB_META), (NEW_FEAT, NEW_META), (R3_FEAT, R3_META)):
        X, meta = np.concatenate([X, np.load(f)]), meta + json.load(open(mf))
    a = {k: np.array([m.get(k, "") for m in meta]) for k in ("vid", "gen", "view", "subset")}
    a["y"] = np.array([m["y"] for m in meta])
    sp = np.array([split_of("genvideo:" + v) for v in a["vid"]], dtype="U8")
    sp[np.isin(a["subset"], ["ood", "wild"])] = "ood"
    own = np.array(["split" in m for m in meta])
    sp[own] = [m["split"] for m, k in zip(meta, own) if k]
    sp[np.char.startswith(a["gen"], "phys-") | (a["gen"] == "real-physics-iq")] = "phys"  # as r3_rows; meta may predate it
    a["split"] = sp
    return X, a


def head_from(path):
    ck = torch.load(path, map_location="cpu")
    h = F.Head(**ck["config"])
    h.load_state_dict(ck["state"])
    return h.eval()


def r3_eval(s, a, thr):
    """{test name: (metric text, ...)} on screen-look views, per video (mean of its frames). Same code for every model."""
    y, vid, gen, sub, sp = a["y"], a["vid"], a["gen"], a["subset"], a["split"]
    scr, ply = a["view"] == "screen", a["view"] == "player"
    te = (sp == "test")
    res = {}

    def fpr(name, mask):
        _, ss = per_video(mask, s, vid, y)
        res[name] = (f"{np.mean(ss > thr):.1%}", f"{np.mean(ss > 0.5):.1%}", str(len(ss)))

    def sep(name, mask):
        yy, ss = per_video(mask, s, vid, y)
        res[name] = (f"{eer(yy, ss):.1%}", f"{auc(yy, ss):.3f}", f"{len(yy)} ({int(yy.sum())} AI)")

    real = lambda m: m & (y == 0) & te & scr
    fpr("real called AI: AIGVDBench, round-2 held-out (41)", real(sub == "aigvd"))
    fpr("real called AI: AIGVDBench, round-3 held-out", real(sub == "r3-aigvd"))
    fpr("real called AI: GenBuster held-out", real(np.isin(sub, ["id", "ood", "wild"])))
    fpr("real called AI: GenVideo held-out", real(sub == "genvideo"))
    for k in ("cartoon", "animation3d", "gameplay", "screencast"):
        fpr(f"real called AI: {k} (archive.org, held-out items)", real(gen == "real-" + k))
    fpr("real called AI: CGI + cartoon (archive.org, held-out)", real(np.isin(gen, ["real-cartoon", "real-animation3d"])))
    fpr("real called AI: CGI + cartoon, player look", np.isin(gen, ["real-cartoon", "real-animation3d"]) & (y == 0) & te & ply)
    fpr("real called AI: AIGVDBench r3, player look", (sub == "r3-aigvd") & (y == 0) & te & ply)
    fpr("real called AI: Physics-IQ real footage (test only)", (gen == "real-physics-iq") & scr)
    gb_real = np.isin(sub, ["id", "ood", "wild"]) & (gen == "real") & te
    for k in ("id", "ood", "wild"):
        sep(f"GenBuster {k} fakes vs held-out real", scr & (gb_real | ((sub == k) & (y == 1) & (sp != "train") & (sp != "dev"))))
    r2_real = (sub == "aigvd") & te
    sep("unseen Veo/Sora/Kling (round-2 set) vs round-2 AIGVDBench real", scr & (r2_real | ((sub == "rapidata") & (sp == "unseen"))))
    sep("Rapidata other generators, held-out prompts vs round-2 AIGVDBench real", scr & (r2_real | ((sub == "rapidata") & te)))
    all_real = (y == 0) & te & np.isin(sub, ["aigvd", "r3-aigvd", "r3-archive"])
    sep("ALL unseen Veo/Sora/Kling (rounds 2+3) vs all round-2/3 held-out real", scr & (all_real | ((y == 1) & (sp == "unseen"))))
    sep("round-3 held-out AI vs round-3 held-out real", scr & (((y == 0) & te & np.isin(sub, ["r3-aigvd", "r3-archive"])) |
                                                                ((y == 1) & te & np.char.startswith(sub, "r3-"))))
    sep("physics benchmark, 30 2026 generators vs Physics-IQ real (all test only)", scr & (sp == "phys"))
    sep("GenVideo held-out", scr & te & (sub == "genvideo"))
    return res


def caught(s, a, thr):
    y, vid, gen, sub, sp = a["y"], a["vid"], a["gen"], a["subset"], a["split"]
    scr, out = a["view"] == "screen", {}
    keep = (y == 1) & np.isin(sp, ["test", "unseen", "ood", "phys"]) & ~np.isin(sub, ["genvideo", "id", "ood"])
    for k, g in sorted(set(zip(sub[keep], gen[keep]))):  # GenBuster wild and Rapidata both have e.g. 'sora'
        _, ss = per_video(scr & keep & (sub == k) & (gen == g), s, vid, y)
        out[(k, g)] = (len(ss), np.mean(ss > thr), np.mean(ss > 0.5), float(ss.min()))
    return out


def main_r3():
    """Retrain on everything incl. round 3; candidates chosen by the mean of per-source dev EERs (videos), never on
    test. Before (shipped head) and after scored by the same r3_eval."""
    from scoring import UNCERTAIN

    thr = UNCERTAIN[1]  # the app says "Likely AI" above this
    X, a = load_all()
    y, sp, sub = a["y"], a["split"], a["subset"]
    tr, dv = sp == "train", sp == "dev"
    hard = tr & (y == 0) & np.isin(sub, ["aigvd", "r3-aigvd", "r3-archive"])  # varied real (CGI, games, YouTube)
    idx = np.where(tr)[0]
    # player look exists only for round 3, which is 2/3 AI: keep as many AI as real player-look rows, or the
    # player controls themselves become a sign of AI (first try: YouTube real with controls 8% -> 19% called AI)
    ply_ai = np.where(tr & (a["view"] == "player") & (y == 1))[0]
    n_real = int((tr & (a["view"] == "player") & (y == 0)).sum())
    bal = np.setdiff1d(idx, np.random.default_rng(0).choice(ply_ai, max(0, len(ply_ai) - n_real), replace=False))
    hard_ix = np.where(hard)[0]
    cands = {"r3: all data": idx, "r3: varied real x3": np.concatenate([idx, hard_ix, hard_ix]),
             "r3: player look balanced": bal, "r3: player look balanced, varied real x3": np.concatenate([bal, hard_ix, hard_ix])}
    groups = {"genvideo": sub == "genvideo", "genbuster id": sub == "id", "round 2": np.isin(sub, ["aigvd", "rapidata"]),
              "round 3": np.char.startswith(sub, "r3-"), "round 3 player look": np.char.startswith(sub, "r3-")}
    scr, ply = a["view"] == "screen", a["view"] == "player"
    models, dev_txt = {}, {}
    for name, ix in cands.items():
        h, _ = train_head(X[ix], y[ix], X[dv], y[dv])
        s = predict(h, X)
        es = {g: eer(*per_video(dv & m & (ply if "player" in g else scr), s, a["vid"], y)) for g, m in groups.items()}
        models[name] = (h, float(np.mean(list(es.values()))))
        dev_txt[name] = ", ".join(f"{g} {e:.1%}" for g, e in es.items())
        print(name, "dev", dev_txt[name], flush=True)
    before = head_from(F.HEAD)
    s_before = predict(before, X)
    es = {g: eer(*per_video(dv & m & (ply if "player" in g else scr), s_before, a["vid"], y)) for g, m in groups.items()}
    dev_txt["shipped (round 2)"] = ", ".join(f"{g} {e:.1%}" for g, e in es.items()) + " (its train/dev differ: rounds 1-2 only)"
    name = min(models, key=lambda k: models[k][1])
    h = models[name][0]
    s_after = predict(h, X)
    rb, ra = r3_eval(s_before, a, thr), r3_eval(s_after, a, thr)
    vid = a["vid"]
    cnt = lambda m: len(set(vid[m]))
    out = ["", "## Round 3 (2026-12-24): varied real video, 2026 generators, player-look augmentation", "",
           "Asked for by Rushi in chat on 2026-12-24 (\"the video and audios are not soo accurate train it first\"). Data from "
           "`tools/fetch_video_r3.py` (sources, licences: packaging/THIRD_PARTY.md; per-clip manifest in train_data/video_r3). "
           "Round-3 clips: 4 frames from frame 8 on, each as captured, screen look and **player look** (letterboxed, "
           "translucent player controls, then screen look). Splits by group (YouTube video, prompt, archive.org item); "
           "Veo / Sora / Kling of every version are test only. Chosen by the mean of per-source dev EERs, test scored once.", "",
           "Round-3 clips per source / generator (train+dev+test+unseen): " + ", ".join(
               f"{g} {cnt((a['gen'] == g) & np.char.startswith(sub, 'r3-'))}" for g in sorted(set(a["gen"][np.char.startswith(sub, "r3-")]))), "",
           "Dev (videos, EER per source): " + "; ".join(f"**{k}**: {v}" for k, v in dev_txt.items()), "",
           f"Chosen: **{name}**. 'Likely AI' threshold in the app = {thr} (scoring.UNCERTAIN); FPR columns give {thr} / 0.5.", "",
           "| Test (screen look, per video) | before (shipped round 2) | after (round 3) | n |", "|---|---|---|---|"]
    for k in rb:
        b, f_ = rb[k], ra[k]
        if k.startswith("real called AI"):
            out.append(f"| {k} | {b[0]} / {b[1]} | {f_[0]} / {f_[1]} | {b[2]} |")
        else:
            out.append(f"| {k}: EER (AUC) | {b[0]} ({b[1]}) | {f_[0]} ({f_[1]}) | {b[2]} |")
    cb, ca = caught(s_before, a, thr), caught(s_after, a, thr)
    out += ["", f"Per generator, held-out / unseen / wild AI videos caught (score > {thr} / > 0.5; lowest video score):", "",
            "| Generator | split | videos | before | after |", "|---|---|---|---|---|"]
    for k, g in sorted(ca, key=lambda t: (t[0] == "wild", unseen(t[1]), t)):
        spl = "GenBuster wild" if k == "wild" else ("unseen, " if unseen(g) else "held-out, ") + k
        b, f_ = cb[(k, g)], ca[(k, g)]
        out.append(f"| {g} | {spl} | {f_[0]} | {b[1]:.0%} / {b[2]:.0%} (min {b[3]:.2f}) | {f_[1]:.0%} / {f_[2]:.0%} (min {f_[3]:.2f}) |")
    torch.save({"config": {"dim": 768, "hidden": 256, "drop": 0.3}, "state": h.state_dict(), "encoder": F.ENCODER,
                "revision": F.REVISION, "trained_on": name}, R3_HEAD)
    open(os.path.join(R3, "round3_report.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"extract": extract, "extract_genbuster": extract_genbuster, "extract_new": extract_new, "train": main_train,
     "extract_r3": extract_r3, "train_r3": main_r3}[sys.argv[1]]()
