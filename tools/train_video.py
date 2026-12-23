"""Train and test the video-frame head (frame_ssl.py) on GenVideo (sshaiton/GenVideo-50k-shard, MIT): shuffled real
videos and videos from many text/image-to-video generators, labelled with the generator.
Authorised by Rushi in chat on 2026-12-22 ("train, test from the internet"); does not touch DATASET_APPROVED.txt.

  python tools/train_video.py extract   # CLIP features of 4 frames per video, original + screen-captured look
  python tools/train_video.py train     # experiments + report, saves models/frame_head.pt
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


def early_frames(path, n=FRAMES, step=15):
    """n frames from the first ~2 s, read sequentially: far cheaper than seeking in long high-resolution videos."""
    cap, out, i = cv2.VideoCapture(path), [], 0
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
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


if __name__ == "__main__":
    {"extract": extract, "extract_genbuster": extract_genbuster, "extract_new": extract_new, "train": main_train}[sys.argv[1]]()
