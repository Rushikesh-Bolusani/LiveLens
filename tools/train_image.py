"""Train and test the image head (image_ssl.py). Authorised by Rushi in chat on 2026-12-22 ("train, test from the
internet"); does not touch DATASET_APPROVED.txt. Data lives outside the repo, in train_data/image.

  ComplexDataLab/OpenFake @ d55c35d7 (CC BY-NC 4.0): core/train -> train + dev, core/test -> test (prompt-disjoint)
  TheKernel01/Tiny-GenImage @ 89c4fe9e (CC BY-NC-SA 4.0): validation split -> cross-dataset test only

  python tools/train_image.py fetch     # sample + download (balanced, capped per generator)
  python tools/train_image.py extract     # CLIP features of orig / matched / screen views
  python tools/train_image.py app_scores  # the current app model's (scoring.score_image) scores of the same views
  python tools/train_image.py train     # experiments + report, saves models/image_head.pt
"""
import glob
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import frame_ssl as F  # noqa: E402
import image_ssl as S  # noqa: E402
from metrics import auc, bootstrap_ci, eer  # noqa: E402
from tools.train_video import predict, train_head  # noqa: E402
from tools.train_voice import split_of  # noqa: E402

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data\image"
OF, OF_REV = "ComplexDataLab/OpenFake", "d55c35d7425ae688a161c5026000352e0e91d331"
GI, GI_REV = "TheKernel01/Tiny-GenImage", "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"
GI_GEN = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "image_training.md")
VIEWS = ("orig", "matched", "screen")
# (split, real, ai, cap per generator): train pool is split prompt-disjointly into train/dev
PLAN = {"train": (2600, 2600, 150), "test": (700, 700, 45)}


def group_of(prompt, idx):
    """Independence unit: the prompt (OpenFake fakes share prompts/captions with reals)."""
    return "p_" + hashlib.sha1((prompt or f"row{idx}").strip().lower().encode()).hexdigest()[:12]


def take(row, cnt, per_gen, n_real, n_ai, cap):
    """Balanced sampling: True if this row is kept (its class not full; AI rows also under the per-generator cap).
    Updates the counters."""
    y = int(row["label"] != "real")
    if cnt[y] >= (n_ai if y else n_real) or (y and per_gen.get(row["model"], 0) >= cap):
        return False
    cnt[y] += 1
    per_gen[row["model"]] = per_gen.get(row["model"], 0) + 1
    return True


def rows(split, off, length=50):
    for k in range(4):
        try:
            r = requests.get("https://datasets-server.huggingface.co/rows", timeout=120, params=dict(
                dataset=OF, config="core", split=split, offset=off, length=length))
            if r.status_code == 422:  # server's scan-size limit for this offset: caller tries another offset
                return []
            if "rows" in r.json():
                return r.json()["rows"]
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (k + 1))
    return []


def get_bytes(url):
    for k in range(4):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            time.sleep(3 * (k + 1))
    return None


def fetch_openfake(split):
    n_real, n_ai, cap = PLAN[split]
    d = os.path.join(ROOT, "openfake", split)
    os.makedirs(d, exist_ok=True)
    mpath = os.path.join(d, "meta.jsonl")
    out = [json.loads(l) for l in open(mpath)] if os.path.exists(mpath) else []
    per_gen, cnt, seen = {}, {0: 0, 1: 0}, {r["idx"] for r in out}
    for r in out:
        per_gen[r["gen"]] = per_gen.get(r["gen"], 0) + 1
        cnt[r["y"]] += 1
    total = 2300034 if split == "train" else 91397
    rng = random.Random(42 if split == "train" else 43)
    for _ in range(1500):
        if cnt[0] >= n_real and cnt[1] >= n_ai:
            break
        batch = []
        for r in rows(split, rng.randrange(0, total - 100)):
            x, idx = r["row"], r["row_idx"]
            if idx not in seen and take(x, cnt, per_gen, n_real, n_ai, cap):
                seen.add(idx)
                batch.append({"idx": idx, "y": int(x["label"] != "real"), "gen": x["model"], "type": x.get("type"),
                              "release": x.get("release_date"), "group": group_of(x.get("prompt"), idx),
                              "src": x["image"]["src"]})
        with ThreadPoolExecutor(8) as ex:
            data = list(ex.map(get_bytes, [b["src"] for b in batch]))
        with open(mpath, "a") as f:
            for b, raw in zip(batch, data):
                if raw is None:
                    per_gen[b["gen"]] -= 1
                    cnt[b["y"]] -= 1
                    continue
                b["file"] = os.path.join(d, f"{b['idx']}.img")
                open(b["file"], "wb").write(raw)
                del b["src"]
                out.append(b)
                f.write(json.dumps(b) + "\n")
        print(split, len(out), flush=True)
    print(split, "per generator:", sorted(per_gen.items(), key=lambda kv: -kv[1]))


def fetch_genimage(per_gen=125, n_real=1000):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    d = os.path.join(ROOT, "genimage")
    os.makedirs(d, exist_ok=True)
    rng, out = random.Random(44), []
    for i in range(4):
        p = hf_hub_download(GI, f"data/validation-0000{i}-of-00004.parquet", repo_type="dataset", revision=GI_REV,
                            local_dir=d)
        t = pq.read_table(p)
        for j, (img, gen) in enumerate(zip(t.column("image").to_pylist(), t.column("generator").to_pylist())):
            out.append({"idx": f"{i}_{j}", "gen": GI_GEN[gen], "y": int(gen != 0), "bytes": img["bytes"]})
    keep = []
    for g in GI_GEN:
        rows_g = [r for r in out if r["gen"] == g]
        keep += rng.sample(rows_g, min(len(rows_g), n_real if g == "Real" else per_gen))
    with open(os.path.join(d, "meta.jsonl"), "w") as f:
        for r in keep:
            r["file"] = os.path.join(d, f"{r['idx']}.img")
            open(r["file"], "wb").write(r.pop("bytes"))
            r["group"] = "gi_" + r["idx"]  # no prompt / source id in this set: each image is its own unit
            f.write(json.dumps(r) + "\n")
    print("genimage", len(keep))


def fetch():
    for split in PLAN:
        fetch_openfake(split)
    fetch_genimage()


SOURCES = {"of_train": "openfake/train", "of_test": "openfake/test", "genimage": "genimage"}


CHUNK = 400  # records per saved chunk: a crash (RAM is shared with other jobs) loses at most one chunk


def chunks(kind, src):
    return sorted(glob.glob(os.path.join(ROOT, "feat", f"{kind}_{src}_*.json")))


def extract(kind):
    """kind 'clip': CLIP features of every view -> feat/clip_<src>_<k>.npy/.json; kind 'app': the current app model's
    score of the same views (test sets only) -> feat/app_<src>_<k>.json. Separate processes: the GPU is shared."""
    os.makedirs(os.path.join(ROOT, "feat"), exist_ok=True)
    if kind == "app":
        from scoring import detector, score_image as app_score
        det = detector("image")
    for src, path in SOURCES.items():
        if kind == "app" and src == "of_train":
            continue
        recs = [json.loads(l) for l in open(os.path.join(ROOT, path, "meta.jsonl"))]
        for k in range(0, len(recs), CHUNK):
            out = os.path.join(ROOT, "feat", f"{kind}_{src}_{k:05d}.json")
            if os.path.exists(out):
                continue
            feats, meta, app, buf = [], [], {}, []
            for r in recs[k:k + CHUNK]:
                try:
                    img = Image.open(r["file"])
                    img.draft("RGB", (2048, 2048))  # shortcut: huge JPEGs decoded at 1/2-1/4 scale (RAM); both models see 224 px
                    img.load()
                except Exception as e:  # truncated / unreadable download: skip, counted in the log
                    print("skip", r["file"], e, flush=True)
                    continue
                info = {"src": src, "id": f"{src}:{r['idx']}", "y": r["y"], "gen": r["gen"], "group": r["group"],
                        "fmt": img.format, "size": list(img.size)}
                # per-image seed: both passes build identical screen views
                for v, im in S.views(img, random.Random(r["file"])).items():
                    if kind == "app":
                        app[f"{info['id']}|{v}"] = app_score(im, det)
                    else:
                        buf.append(im), meta.append(dict(info, view=v))
                if len(buf) >= 48:
                    feats.append(F.embed(buf).numpy()), buf.clear()
            if kind == "app":
                json.dump(app, open(out, "w"))
            else:
                if buf:
                    feats.append(F.embed(buf).numpy())
                np.save(out[:-5] + ".npy", np.concatenate(feats))
                json.dump(meta, open(out, "w"))
            print(kind, src, k + CHUNK, len(recs), flush=True)


def row(name, y, s, g):
    lo, hi = bootstrap_ci(auc, y, s, groups=g)
    return (f"| {name} | {len(y)} ({int(y.sum())} AI) | {auc(y, s):.3f} [{lo:.3f}, {hi:.3f}] | {eer(y, s):.1%} | "
            f"{np.mean(s[y == 0] >= 0.5):.1%} | {np.mean(s[y == 1] < 0.5):.1%} |")


def main_train():
    files = [f for k in SOURCES for f in chunks("clip", k)]
    X = np.concatenate([np.load(f[:-5] + ".npy") for f in files])
    meta = sum((json.load(open(f)) for f in files), [])
    scores = {}
    for f in chunks("app", "of_test") + chunks("app", "genimage"):
        scores.update(json.load(open(f)))
    col = lambda k: np.array([m.get(k) for m in meta])  # noqa: E731
    y, src, gen, view, grp = col("y"), col("src"), col("gen"), col("view"), col("group")
    app = np.array([scores.get(f"{m['id']}|{m['view']}", np.nan) for m in meta], float)
    sp = np.array([split_of("of:" + g, test=0.0, dev=0.15) for g in grp])
    sp[src == "of_test"], sp[src == "genimage"] = "test", "ood"
    train_groups = set(grp[src == "of_train"])
    leak = (src == "of_test") & np.isin(grp, list(train_groups))
    sp[leak] = "dropped"  # test prompt also in the train pool
    tr, dv, scr = sp == "train", sp == "dev", view == "screen"
    # candidates, chosen on dev EER of the screen view (what the app sees); test is not looked at
    cands = {"all views": tr, "orig only": tr & (view == "orig"), "screen only": tr & scr}
    models = {k: train_head(X[m], y[m], X[dv], y[dv], epochs=40) for k, m in cands.items()}
    dev_eer = {k: eer(y[dv & scr], predict(h, X[dv & scr])) for k, (h, _) in models.items()}
    name = min(dev_eer, key=dev_eer.get)
    h = models[name][0]
    s = predict(h, X)
    te, ood = sp == "test", sp == "ood"
    o = view == "orig"
    big = np.array([max(m["size"]) >= 1024 for m in meta])
    ids = {k: len(set(col("id")[sp == k])) for k in ("train", "dev", "test", "ood", "dropped")}
    out = ["# Image detector training report", "",
           f"Frozen CLIP ViT-L/14 ({F.REVISION[:8]}) + trained MLP head (`image_ssl.py`, UnivFD recipe). Each image in 3 "
           "views: **orig** (file as published), **matched** (JPEG q90, max side 512: removes the PNG-vs-JPEG and size "
           "shortcut), **screen** (downscaled to 480/720/1024 px + JPEG q55-90: what the app's screenshot sees). "
           "FPR / FNR at threshold 0.5. AUC 95% CI: bootstrap over prompt groups (`metrics.bootstrap_ci`).", "",
           f"Data: {OF} @ {OF_REV[:8]} (CC BY-NC 4.0) core/train -> train/dev (prompt-disjoint), core/test -> test "
           f"(rows whose prompt also occurs in the train pool dropped); {GI} @ {GI_REV[:8]} (CC BY-NC-SA 4.0) "
           "validation -> cross-dataset test only (older generators + ImageNet reals, never trained on).", "",
           "Images: " + ", ".join(f"{k} {v}" for k, v in ids.items()), "",
           "Shortcut check (orig view, share with max side >= 1024 px, real / AI): " + ", ".join(
               f"{k} {np.mean(big[(src == k) & o & (y == 0)]):.0%} / {np.mean(big[(src == k) & o & (y == 1)]):.0%}"
               for k in ("of_train", "of_test", "genimage")) + ". Formats as served: " + ", ".join(
               f"{k} {'/'.join(sorted(set(col('fmt')[src == k].tolist())))}" for k in ("of_train", "of_test", "genimage")) + ".", "",
           "Dev EER (screen view) per candidate: " + ", ".join(f"{k} {v:.1%}" for k, v in dev_eer.items()) +
           f". Shipped: **{name}**.", "",
           "| Model | Test set (view) | n | AUC [95% CI] | EER | FPR (real called AI) | FNR (AI missed) |",
           "|---|---|---|---|---|---|---|"]
    for mname, score in (("new head", s), ("current app (Organika/sdxl-detector)", app)):
        for setname, m in (("OpenFake test", te), ("Tiny-GenImage (cross-dataset)", ood)):
            for v in VIEWS:
                k = m & (view == v)
                out.append(f"| {mname} | " + row(f"{setname} ({v})", y[k], score[k], grp[k])[2:])
    out += ["", "## Per generator, OpenFake test, screen view (share of AI images caught at 0.5)", "",
            "| Generator | n | new head | current app |", "|---|---|---|---|"]
    for g in sorted(set(gen[te & (y == 1)])):
        k = te & scr & (gen == g)
        out.append(f"| {g} | {k.sum()} | {np.mean(s[k] >= 0.5):.0%} | {np.mean(app[k] >= 0.5):.0%} |")
    for g in sorted(set(gen[te & (y == 0)])):
        k = te & scr & (gen == g)
        out.append(f"| real: {g} | {k.sum()} | {np.mean(s[k] >= 0.5):.0%} called AI | {np.mean(app[k] >= 0.5):.0%} called AI |")
    out += ["", "## Tiny-GenImage per generator, screen view (caught at 0.5)", "",
            "| Generator | n | new head | current app |", "|---|---|---|---|"]
    for g in GI_GEN:
        k = ood & scr & (gen == g)
        if not k.any():  # SD14 has no rows in Tiny-GenImage's validation split
            continue
        lab = "real (called AI)" if g == "Real" else g
        out.append(f"| {lab} | {k.sum()} | {np.mean(s[k] >= 0.5):.0%} | {np.mean(app[k] >= 0.5):.0%} |")
    # OpenFake's test generators are (almost) all absent from its train split, so the test rows above are already
    # unseen-generator numbers; LOGO here is within the train pool: drop one generator from training, score all of
    # its pool images against the dev reals.
    out += ["", f"## Leave one generator out (train pool, {name}; trained without it; its images vs dev reals, screen "
            "view)", "", "| Unseen generator | AI images | caught at 0.5 | AUC vs real |", "|---|---|---|---|"]
    pool = src == "of_train"
    for g in sorted(set(gen[pool & (y == 1)])):
        if (pool & (gen == g) & scr).sum() < 40:
            continue
        ktr, kdv = cands[name] & (gen != g), dv & (gen != g)
        hg, _ = train_head(X[ktr], y[ktr], X[kdv], y[kdv], epochs=20)
        k = pool & scr & ((gen == g) | (dv & (y == 0)))
        sg = predict(hg, X[k])
        out.append(f"| {g} | {int(y[k].sum())} | {np.mean(sg[y[k] == 1] >= 0.5):.0%} | {auc(y[k], sg):.3f} |")
    out += ["", "## Provenance", "",
            f"- Encoder: {F.ENCODER} @ {F.REVISION} (MIT, github.com/openai/CLIP), frozen.",
            f"- Train/dev/test: {OF} @ {OF_REV} (CC BY-NC 4.0): core/train (train pool, sampled via the HF "
            "datasets-server rows API, seed 42, AI capped at 150 per generator) and core/test (seed 43, cap 45).",
            f"- Cross-dataset: {GI} @ {GI_REV} (CC BY-NC-SA 4.0), validation split, 1000 real + 125 per generator.",
            "- Current app model: Organika/sdxl-detector @ b37fede8 via `scoring.score_image` (unchanged).",
            "- Model and view set chosen on dev only; the test sets were scored once with the shipped head."]
    torch.save({"config": {"dim": 768, "hidden": 256, "drop": 0.3}, "state": h.state_dict(), "encoder": F.ENCODER,
                "revision": F.REVISION, "trained_on": f"{OF}@{OF_REV} core/train, {name}"}, S.HEAD)
    open(REPORT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"fetch": fetch, "fetch_openfake_train": lambda: fetch_openfake("train"),
     "fetch_openfake_test": lambda: fetch_openfake("test"), "fetch_genimage": fetch_genimage,
     "extract": lambda: extract("clip"), "app_scores": lambda: extract("app"), "train": main_train}[sys.argv[1]]()
