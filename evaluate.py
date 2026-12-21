"""Baseline evaluation (plan Sections 7, 8). Usage:
    python evaluate.py voice                 # dev split: pick threshold for target FPR, report everything
    python evaluate.py voice --test          # test split ONCE per final configuration, using the dev threshold
Every run starts with require_approval(): no approved dataset, no evaluation."""
import argparse
import csv
import datetime
import json
import os

import numpy as np
import yaml

import metrics as M
from dataset import MANIFEST, load, require_approval

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = yaml.safe_load(open(os.path.join(HERE, "config.yaml")))
REPORTS = os.path.join(HERE, CFG["reports"])


def matched(img, side=512, q=90):
    """Plan 7.3b: same max side and same JPEG encoding for every image, removing size/format shortcuts."""
    import io

    from PIL import Image

    img = img.copy(); img.thumbnail((side, side))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class ScreenShow:
    """Plan 7.3c: show the image on screen and capture it with the app's own capture code (the live-app gap)."""

    def __init__(self, side=512):
        import tkinter as tk

        self.tk, self.side = tk, side
        self.root = tk.Tk(); self.root.overrideredirect(True); self.root.attributes("-topmost", True)
        self.root.geometry(f"{side}x{side}+40+40"); self.label = tk.Label(self.root, bd=0, bg="black"); self.label.pack()

    def __call__(self, img):
        from PIL import ImageTk

        from capture import grab

        img = img.copy(); img.thumbnail((self.side, self.side))
        ph = ImageTk.PhotoImage(img)
        self.label.config(image=ph); self.root.geometry(f"{img.width}x{img.height}+40+40")
        for _ in range(3):
            self.root.update(); self.root.after(60); self.root.update()
        return grab({"left": self.root.winfo_rootx(), "top": self.root.winfo_rooty(), "width": img.width, "height": img.height})


def scorer(modality, model=None, condition="original"):
    """Returns f(path) -> P(AI) or None (cannot judge). `model` picks e.g. image_alt or AASIST."""
    if modality == "text":
        from scoring import detector, score_text

        det = detector(model or "text")
        return lambda p: score_text(open(p, encoding="utf-8").read(), det=det)
    if modality == "image":
        from PIL import Image

        from scoring import detector, score_image

        det = detector(model or "image")
        prep = {"original": lambda im: im, "matched": matched, "screen": ScreenShow() if condition == "screen" else None}[condition]
        return lambda p: score_image(prep(Image.open(p).convert("RGB")), det=det)
    if modality == "voice":
        import soundfile as sf

        from voice import score_voice

        def f(p):
            x, sr = sf.read(p, dtype="float32")
            return score_voice(x, sr, name=model or "AASIST-L")
        return f
    raise ValueError(modality)


def score_split(modality, split, model=None, rows=None, root=None, condition="original"):
    rows = [r for r in (rows or load()) if r["modality"] == modality and r["split"] == split]
    root = root or os.path.dirname(MANIFEST)
    f = scorer(modality, model, condition)
    for i, r in enumerate(rows):
        r["score"] = f(os.path.join(root, r["path"]))
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    return rows


def report(rows, thr, target):
    """Metrics on judged rows (score not None). Group-bootstrap CIs use group_id as the independence unit."""
    judged = [r for r in rows if r["score"] is not None]
    y = np.array([r["label"] == "ai" for r in judged], int)
    s = np.array([r["score"] for r in judged], float)
    g = np.array([r["group_id"] for r in judged])
    out = {"n": len(rows), "n_judged": len(judged), "n_not_judged": len(rows) - len(judged),
           "n_real": int((y == 0).sum()), "n_ai": int((y == 1).sum()), "threshold": thr, "target_fpr": target}
    if len(set(y)) < 2:
        return out | {"error": "need both classes"}
    out["auc"], out["auc_ci"] = M.auc(y, s), M.bootstrap_ci(M.auc, y, s, n=CFG["bootstrap_n"], groups=g)
    out["eer"], out["eer_ci"] = M.eer(y, s), M.bootstrap_ci(M.eer, y, s, n=CFG["bootstrap_n"], groups=g)
    out["at_threshold"] = M.rates(y, s, thr)
    out["fpr_ci"] = M.bootstrap_ci(lambda a, b: M.rates(a, b, thr)["fpr"], y, s, n=CFG["bootstrap_n"], groups=g)
    from scoring import UNCERTAIN

    sure = (s < UNCERTAIN[0]) | (s > UNCERTAIN[1])
    out["uncertain_band"] = {"band": UNCERTAIN, "share_uncertain": float(1 - sure.mean()),
                             "accuracy_excl_uncertain": float(((s[sure] >= thr) == y[sure]).mean()) if sure.any() else None}
    gens = {}
    for r in judged:
        if r["label"] == "ai":
            gens.setdefault(r["generator_or_tool"] or "-", []).append(r["score"] >= thr)
    out["recall_per_generator"] = {k: {"n": len(v), "recall": float(np.mean(v))} for k, v in sorted(gens.items())}
    err = sorted(judged, key=lambda r: -abs(r["score"] - (r["label"] == "ai")))[:10]
    out["worst_10"] = [{"id": r["id"], "label": r["label"], "score": round(r["score"], 3), "path": r["path"],
                        "gen": r["generator_or_tool"]} for r in err]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("modality", choices=["text", "image", "voice"])
    ap.add_argument("--model", help="alternative model key, e.g. image_alt or AASIST")
    ap.add_argument("--test", action="store_true", help="evaluate the test split ONCE with the dev threshold")
    ap.add_argument("--condition", default="original", choices=["original", "matched", "screen"], help="image only (plan 7.3)")
    a = ap.parse_args(argv)
    require_approval()
    tag = f"{a.modality}_{a.model or 'default'}" + ("" if a.condition == "original" else f"_{a.condition}")
    os.makedirs(REPORTS, exist_ok=True)
    thr_file = os.path.join(REPORTS, f"{tag}_dev_threshold.json")
    if a.test:
        if not os.path.exists(thr_file):
            raise SystemExit("Run the dev split first: the threshold must come from dev.")
        thr = json.load(open(thr_file))["threshold"]
        with open(os.path.join(REPORTS, "test_runs.log"), "a") as f:  # honesty log: every test run is recorded
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {tag} thr={thr}\n")
    rows = score_split(a.modality, "test" if a.test else "dev", a.model, condition=a.condition)
    if not a.test:
        judged = [r for r in rows if r["score"] is not None]
        thr = M.threshold_for_fpr([r["label"] == "ai" for r in judged], [r["score"] for r in judged], CFG["target_fpr"])
        json.dump({"threshold": thr, "target_fpr": CFG["target_fpr"]}, open(thr_file, "w"))
    split = "test" if a.test else "dev"
    with open(os.path.join(REPORTS, f"{tag}_{split}_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "label", "score", "generator_or_tool", "group_id", "path"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    out = report(rows, thr, CFG["target_fpr"])
    json.dump(out, open(os.path.join(REPORTS, f"{tag}_{split}_metrics.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("worst_10", "recall_per_generator")}, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()
