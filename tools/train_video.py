"""Train and test the video-frame head (frame_ssl.py) on GenVideo (sshaiton/GenVideo-50k-shard, MIT): shuffled real
videos and videos from many text/image-to-video generators, labelled with the generator.
Authorised by Rushi in chat on 2026-12-22 ("train, test from the internet"); does not touch DATASET_APPROVED.txt.

  python tools/train_video.py extract   # CLIP features of 4 frames per video, original + screen-captured look
  python tools/train_video.py train     # experiments + report, saves models/frame_head.pt
Round 3: authorised by Rushi in chat on 2026-12-24 ("the video and audios are not soo accurate train it first");
data from tools/fetch_video_r3.py.
  python -I tools/train_video.py extract_r3   # 4 frames per round-3 clip x (as captured, screen look, player look)
  python tools/train_video.py train_r3        # before/after on the same tests, saves models/frame_head_r3.pt
Round 4: authorised by Rushi in chat on 2026-12-25 ("The model needs video and audio training instead, because it is
giving wrong readings", "dont ask me anything, just do it"); data from tools/fetch_video_r4.py.
  python -I tools/train_video.py extract_r4   # re-fetched round 1-2 clips x (as captured, screen, player, player 2nd view)
  python tools/train_video.py train_r4        # shipped vs r3 vs r4, incl. the app's decide_early path; frame_head_r4.pt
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
    Xt = X if torch.is_tensor(X) else torch.from_numpy(X).to(dev)  # a tensor already on the GPU is used as is
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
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
    chunks = X.split(4096) if torch.is_tensor(X) else (torch.from_numpy(c) for c in np.array_split(X, max(1, len(X) // 512)))
    return np.concatenate([torch.sigmoid(h(c.to(dev))).cpu().numpy() for c in chunks])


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
    """Every feature set with its split: GenVideo / GenBuster as in main_train, round 2 + 3 (+ 4) from their meta.
    Clips re-fetched in round 4 keep only their round-4 rows (same vid keys, so the same splits). Read via mmap into
    one float16 array (RAM is tight). a["k"] = frame number within a clip and view."""
    sets = [(FEAT, META), (GB_FEAT, GB_META), (NEW_FEAT, NEW_META), (R3_FEAT, R3_META)]
    sets += [(R4_FEAT, R4_META)] if os.path.exists(R4_META) else []
    r4 = {m["vid"] for m in json.load(open(R4_META))} if os.path.exists(R4_META) else set()
    meta, keeps = [], []
    for f, mf in sets:
        m_ = json.load(open(mf))
        k = np.array([mf == R4_META or x["vid"] not in r4 for x in m_])
        meta += [dict(x, subset=x.get("subset", "genvideo")) for x, kk in zip(m_, k) if kk]
        keeps.append(k)
    X, i = np.empty((len(meta), 768), np.float16), 0
    for (f, _), k in zip(sets, keeps):
        n = int(k.sum())
        X[i:i + n] = np.load(f, mmap_mode="r")[k]
        i += n
    a = {k: np.array([m.get(k, "") for m in meta]) for k in ("vid", "gen", "view", "subset")}
    a["y"] = np.array([m["y"] for m in meta])
    cnt, k = {}, []
    for m in meta:
        key = (m["vid"], m["view"])
        k.append(cnt.get(key, 0))
        cnt[key] = k[-1] + 1
    a["k"] = np.array(k)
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


R4 = os.path.join(ROOT, "video_r4")
R4_FEAT, R4_META = os.path.join(ROOT, "video_r4_features.npy"), os.path.join(ROOT, "video_r4_meta.json")
R4_HEAD = os.path.join(F.MODELS, "frame_head_r4.pt")
APP_VIEWS = ("player", "player2")


def extract_r4():
    """Round-4 clips (tools/fetch_video_r4.py: round 1-2 sources re-fetched): 4 frames as in round 3, each as captured,
    screen look, player look, and that player frame re-compressed the way frame_ssl.score_frame scores it a second
    time (480 px, q75), so the app's frame score can be rebuilt (app_path)."""
    rng = random.Random(46)
    feats, meta = [], []
    rows = [json.loads(l) for src in ("gb", "genvideo", "aigvd", "rapidata") for p in [os.path.join(R4, src, "manifest.jsonl")]
            if os.path.exists(p) for l in open(p, encoding="utf-8")]
    for i, r in enumerate(rows):
        p = os.path.join(R4, r["file"])
        fr = early_frames(p, step=12, start=8)
        if len(fr) < FRAMES:
            fr = max(fr, early_frames(p, step=3, start=0), key=len)
        if not fr:
            continue
        ply = [player_like(f, rng) for f in fr]
        views = [("orig", f) for f in fr] + [("screen", F.screen_like(f, side=rng.choice([360, 480, 720]), quality=rng.randint(50, 90))) for f in fr]
        views += [("player", v) for v in ply] + [("player2", F.screen_like(v, 480, 75)) for v in ply]
        feats.append(F.embed([v for _, v in views]).numpy())
        keep = {k: r[k] for k in ("vid", "y", "gen", "subset", "split") if k in r}
        meta += [dict(keep, view=v) for v, _ in views]
        if i % 200 == 0:
            print("r4", i, len(rows), r["gen"], flush=True)
    np.save(R4_FEAT, np.concatenate(feats))
    json.dump(meta, open(R4_META, "w"))
    print("r4 features", np.load(R4_FEAT, mmap_mode="r").shape)


def balance_views(ix, a, seed=0, views=APP_VIEWS):
    """Training rows where a player look is no sign of either class: within each source that has both classes keep as
    many real as AI player-look rows, then the same across all sources. Other views are left as they are."""
    rng = np.random.default_rng(seed)
    y, sub = a["y"], a["subset"]
    pv, rest = ix[np.isin(a["view"][ix], views)], ix[~np.isin(a["view"][ix], views)]

    def even(r, f):
        n = min(len(r), len(f))
        return [rng.choice(r, n, replace=False), rng.choice(f, n, replace=False)]

    keep = []
    for s_ in np.unique(sub[pv]):
        r, f = pv[(sub[pv] == s_) & (y[pv] == 0)], pv[(sub[pv] == s_) & (y[pv] == 1)]
        keep += even(r, f) if len(r) and len(f) else [r, f]
    pv = np.concatenate(keep)
    return np.concatenate([rest] + even(pv[y[pv] == 0], pv[y[pv] == 1]))


def app_path(s, a, mask):
    """(labels, P(AI)) per video the way livelens.decide_early gets it: a frame's score = mean of the head on the
    player-look grab and on its 480 px re-compression (frame_ssl.score_frame; round 3 has only the first), frames in
    order, stopped by livelens.settle with the app's EARLY numbers (all frames used at most)."""
    from livelens import EARLY, settle

    m = np.where(mask & np.isin(a["view"], APP_VIEWS))[0]
    per, lab = {}, {}
    for i in m:
        per.setdefault(a["vid"][i], {}).setdefault(a["k"][i], []).append(s[i])
        lab[a["vid"][i]] = a["y"][i]
    keys = sorted(per)
    out = []
    for v in keys:
        fr = [float(np.mean(per[v][k])) for k in sorted(per[v])]
        out.append(next(p for n in range(1, len(fr) + 1) if (p := settle(fr[:n], *EARLY["video"], kmax=len(fr))) is not None))
    return np.array([lab[v] for v in keys]), np.array(out)


R4_REAL = {"AIGVDBench (YouTube) round 2": lambda a: a["subset"] == "aigvd",
           "AIGVDBench (YouTube) round 3": lambda a: a["subset"] == "r3-aigvd",
           "GenBuster": lambda a: np.isin(a["subset"], ["id", "ood", "wild"]),
           "GenVideo": lambda a: a["subset"] == "genvideo",
           "CGI + cartoon (archive.org)": lambda a: np.isin(a["gen"], ["real-cartoon", "real-animation3d"])}


def r4_eval(s, a, thr):
    """r3_eval plus, per source, real called AI with the player look (per video mean) and on the app's own path
    (app_path, 'Likely AI' = above thr), and AI caught / EER on the app path. Held-out clips only."""
    res = r3_eval(s, a, thr)
    y, sp, te = a["y"], a["split"], a["split"] == "test"
    rates_ply, rates_app, pooled = [], [], []
    for name, sel in R4_REAL.items():
        m = sel(a) & (y == 0) & te
        _, ss = per_video(m & (a["view"] == "player"), s, a["vid"], y)
        _, sa = app_path(s, a, m)
        if len(sa):
            res[f"real called AI, player look: {name}"] = (f"{np.mean(ss > thr):.1%}", f"{np.mean(ss > 0.5):.1%}", str(len(ss)))
            res[f"real called AI, APP PATH: {name}"] = (f"{np.mean(sa > thr):.1%}", f"{np.mean(sa > 0.5):.1%}", str(len(sa)))
            rates_ply.append(np.mean(ss > thr)), rates_app.append(np.mean(sa > thr)), pooled.append(sa)
    pooled = np.concatenate(pooled)
    res["real called AI, player look: mean of the sources above"] = (f"{np.mean(rates_ply):.1%}", "", "")
    res["real called AI, APP PATH: mean of the sources above"] = (f"{np.mean(rates_app):.1%}", "", "")
    res["real called AI, APP PATH: all held-out real pooled"] = (f"{np.mean(pooled > thr):.1%}", f"{np.mean(pooled > 0.5):.1%}", str(len(pooled)))
    real_te = (y == 0) & te & ~(a["split"] == "phys")
    for name, ai in (("GenBuster wild", (a["subset"] == "wild") & (y == 1)), ("GenBuster ood", (a["subset"] == "ood") & (y == 1)),
                     ("unseen Veo/Sora/Kling (all rounds)", (y == 1) & (sp == "unseen")),
                     ("held-out AI, rounds 2-3", (y == 1) & te & np.isin(a["subset"], ["rapidata", "r3-rapidata", "r3-aigvd"])),
                     ("GenBuster id held-out AI", (a["subset"] == "id") & (y == 1) & te)):
        yy, pp = app_path(s, a, real_te | ai)
        if (yy == 1).any():
            res[f"APP PATH {name} vs all held-out real"] = (f"{eer(yy, pp):.1%}", f"{auc(yy, pp):.3f}", f"{len(yy)} ({int(yy.sum())} AI)")
            res[f"AI caught, APP PATH: {name}"] = (f"{np.mean(pp[yy == 1] > thr):.1%}", f"{np.mean(pp[yy == 1] > 0.5):.1%}", str(int(yy.sum())))
    return res


def main_r4():
    """Round 4: every source shown with the player look, balanced real / AI (balance_views); candidates chosen on
    dev (mean per-source EER on screen and app path + mean player-look real-called-AI); shipped, r3 and r4 heads
    then scored on test by the same r4_eval, once."""
    from scoring import UNCERTAIN

    thr = UNCERTAIN[1]
    X, a = load_all()
    dev_ = F.device()
    Xg = torch.from_numpy(X).to(dev_)
    del X
    y, sp, sub = a["y"], a["split"], a["subset"]
    tr, dv = np.where(sp == "train")[0], sp == "dev"
    hard = np.where((sp == "train") & (y == 0) & np.isin(sub, ["aigvd", "r3-aigvd", "r3-archive", "id"]))[0]
    cands = {"r4: player look balanced per source": balance_views(tr, a),
             "r4: balanced, varied real x3": balance_views(np.concatenate([tr, hard, hard]), a),
             "r4: balanced, player-look rows x2": (lambda b: np.concatenate([b, b[np.isin(a["view"][b], APP_VIEWS)]]))(balance_views(tr, a))}
    groups = {"genvideo": sub == "genvideo", "genbuster id": sub == "id", "round 2": np.isin(sub, ["aigvd", "rapidata"]),
              "round 3": np.char.startswith(sub, "r3-")}
    dvix = torch.from_numpy(np.where(dv)[0]).to(dev_)

    def dev_score(s):
        es, fp = [], []
        for g, m in groups.items():
            es.append(eer(*per_video(dv & m & (a["view"] == "screen"), s, a["vid"], y)))
            yy, pp = app_path(s, a, dv & m)
            if len(set(yy)) == 2:
                es.append(eer(yy, pp))
            if (yy == 0).any():
                fp.append(np.mean(pp[yy == 0] > thr))
        return float(np.mean(es) + np.mean(fp)), f"mean EER {np.mean(es):.1%} + mean app-path real called AI {np.mean(fp):.1%}"

    models, dev_txt = {}, {}
    for name, ix in cands.items():
        ixt = torch.from_numpy(ix).to(dev_)
        h, _ = train_head(Xg[ixt], y[ix], Xg[dvix], y[dv])
        del ixt
        sc, txt = dev_score(predict(h, Xg))
        models[name], dev_txt[name] = (h, sc), txt
        print(name, "dev", txt, flush=True)
    name = min(models, key=lambda k: models[k][1])
    heads = {"shipped (rounds 1-2)": head_from(F.HEAD), "r3 (not shipped)": head_from(R3_HEAD), "r4": models[name][0]}
    for k in ("shipped (rounds 1-2)", "r3 (not shipped)"):
        dev_txt[k] = dev_score(predict(heads[k], Xg))[1] + " (trained on other splits' data mix)"
    scores = {k: predict(h, Xg) for k, h in heads.items()}
    del Xg
    res = {k: r4_eval(s_, a, thr) for k, s_ in scores.items()}
    vid = a["vid"]
    r4c = np.isin(sub, ["id", "ood", "wild", "genvideo", "aigvd", "rapidata"]) & (a["view"] == "player2")
    out = ["", "## Round 4 (2026-12-25): player look on every source, both classes; the app's own decision path", "",
           "Asked for by Rushi in chat on 2026-12-25 (\"The model needs video and audio training instead, because it is giving "
           "wrong readings\"). Round-4 clips (re-fetched round 1-2 sources, `tools/fetch_video_r4.py`) per source / class: " +
           ", ".join(f"{s_} {'AI' if c else 'real'} {len(set(vid[r4c & (sub == s_) & (y == c)]))}" for s_ in sorted(set(sub[r4c])) for c in (0, 1)
                     if (r4c & (sub == s_) & (y == c)).any()), "",
           "Dev: " + "; ".join(f"**{k}**: {v}" for k, v in dev_txt.items()), "",
           f"Chosen on dev: **{name}**. Likely AI above {thr} (scoring.UNCERTAIN); FPR columns give {thr} / 0.5. "
           "APP PATH = frames scored as frame_ssl.score_frame does on a player-look grab, stopped by livelens.settle "
           "(EARLY video 0.35 / 0.7 after 3 frames; at most the clip's 4 frames).", "",
           "| Test (per video) | " + " | ".join(heads) + " | n |", "|---|" + "---|" * len(heads) + "---|"]
    for k in res["r4"]:
        cells = [res[h][k] for h in heads]
        f = (lambda c: f"{c[0]} / {c[1]}" if c[1] else c[0]) if k.startswith(("real called", "AI caught")) else (lambda c: f"{c[0]} ({c[1]})")
        out.append(f"| {k} | " + " | ".join(f(c) for c in cells) + f" | {cells[0][2]} |")
    cs = {k: caught(s_, a, thr) for k, s_ in scores.items()}
    out += ["", f"Per generator, held-out / unseen / wild AI videos caught (screen look, score > {thr}):", "",
            "| Generator | split | videos | " + " | ".join(heads) + " |", "|---|---|---|" + "---|" * len(heads)]
    for k, g in sorted(cs["r4"], key=lambda t: (t[0] == "wild", unseen(t[1]), t)):
        spl = "GenBuster wild" if k == "wild" else ("unseen, " if unseen(g) else "held-out, ") + k
        out.append(f"| {g} | {spl} | {cs['r4'][(k, g)][0]} | " + " | ".join(f"{cs[h][(k, g)][1]:.0%}" for h in heads) + " |")
    torch.save({"config": {"dim": 768, "hidden": 256, "drop": 0.3}, "state": heads["r4"].state_dict(), "encoder": F.ENCODER,
                "revision": F.REVISION, "trained_on": name}, R4_HEAD)
    os.makedirs(R4, exist_ok=True)
    open(os.path.join(R4, "round4_report.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"extract": extract, "extract_genbuster": extract_genbuster, "extract_new": extract_new, "train": main_train,
     "extract_r3": extract_r3, "train_r3": main_r3,
     "extract_r4": extract_r4, "train_r4": main_r4}[sys.argv[1]]()
