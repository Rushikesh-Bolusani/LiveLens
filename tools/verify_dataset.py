"""Automatic dataset verification (plan 6.4). Writes reports/dataset_report.md and reports/previews/.
Does NOT approve anything; Rushi reviews the report, then runs tools/approve_dataset.py."""
import collections
import hashlib
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dataset import MANIFEST, leakage, load, manifest_hash, validate  # noqa: E402

DATA, REPORTS = os.path.dirname(MANIFEST), os.path.join(ROOT, "reports")


def dhash(img, n=8):
    """Perceptual difference hash: near-duplicate images differ in only a few bits."""
    a = np.asarray(img.convert("L").resize((n + 1, n)), dtype=float)
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).ravel()), 2)


def probe(r):
    """Open and decode one sample. Returns (shortcut features dict, preview image or None). Raises if corrupt."""
    p, m = os.path.join(DATA, r["path"]), r["modality"]
    if m == "text":
        t = open(p, encoding="utf-8").read()
        return {"words": len(t.split()), "chars": len(t), "lines": t.count("\n") + 1}, None
    if m == "image":
        from PIL import Image

        img = Image.open(p); img.load()
        q = img.info.get("quality") or (len(img.quantization[0]) if getattr(img, "quantization", None) else None)
        return {"format": img.format, "width": img.width, "height": img.height, "mode": img.mode,
                "exif": bool(img.getexif()), "jpeg_tables": q, "dhash": dhash(img)}, img.convert("RGB")
    if m == "voice":
        import soundfile as sf

        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(1)
        lead = int(np.argmax(np.abs(x) > 0.01)) / sr if np.any(np.abs(x) > 0.01) else len(x) / sr
        return {"sr": sr, "duration": round(len(x) / sr, 2), "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)), 1),
                "lead_silence_s": round(lead, 2), "format": os.path.splitext(p)[1]}, None
    if m == "video":
        import cv2
        from PIL import Image

        cap = cv2.VideoCapture(p)
        ok, f = cap.read()
        if not ok:
            raise ValueError("cannot decode first frame")
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        four = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        cap.release()
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        return {"width": f.shape[1], "height": f.shape[0], "fps": round(fps, 2), "duration": round(n / fps, 1) if fps else None,
                "codec": four, "dhash": dhash(img)}, img
    raise ValueError(f"unknown modality {m}")


def sheet(imgs, path, cell=160, cols=5):
    from PIL import Image

    rows = (len(imgs) + cols - 1) // cols
    out = Image.new("RGB", (cols * cell, max(rows, 1) * cell), "white")
    for i, im in enumerate(imgs):
        im = im.copy(); im.thumbnail((cell, cell))
        out.paste(im, ((i % cols) * cell, (i // cols) * cell))
    out.save(path)


def describe(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        a = np.asarray(vals, float)
        return f"median {np.median(a):g}, range {a.min():g}-{a.max():g}"
    c = collections.Counter(map(str, vals)).most_common(4)
    return ", ".join(f"{k}: {v}" for k, v in c)


def feature_auc(real, ai):
    """How well a trivial feature alone separates the classes (0.5 = not at all; near 0 or 1 = a shortcut).
    Categorical features (format, mode) are encoded by how often each value is AI. None if not computable."""
    from sklearn.metrics import roc_auc_score

    vals = [v for v in real + ai]
    if any(v is None for v in vals) or len(set(map(str, vals))) < 2:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        share = {k: sum(str(x) == k for x in ai) / sum(str(x) == k for x in vals) for k in set(map(str, vals))}
        vals = [share[str(v)] for v in vals]
    return float(roc_auc_score([0] * len(real) + [1] * len(ai), vals))


def main():
    rows = load()
    os.makedirs(os.path.join(REPORTS, "previews"), exist_ok=True)
    L = ["# Dataset verification report", "", f"Manifest: `data/manifest.csv`, {len(rows)} rows", ""]
    problems = validate(rows, root=DATA)
    L += ["## 7. Manifest validation, licence", "", *(f"- {p}" for p in problems)] if problems else \
         ["## 7. Manifest validation, licence", "", "All rows valid: columns, labels, splits, licence, group_id, files exist.", ""]
    L.append("Consent for voice and face data must be documented in the `notes` column; reviewed by hand.\n")

    feats, previews, corrupt, hashes = {}, {}, [], collections.defaultdict(list)
    for r in rows:
        p = os.path.join(DATA, r["path"])
        try:
            feats[r["id"]], previews[r["id"]] = probe(r)
            hashes[hashlib.sha256(open(p, "rb").read()).hexdigest()].append(r["id"])
        except Exception as e:
            corrupt.append(f"{r['id']} ({r['path']}): {e}")
    L += ["## 1. File integrity", "", f"{len(rows) - len(corrupt)} of {len(rows)} decode."] + [f"- CORRUPT {c}" for c in corrupt] + [""]

    L += ["## 2. Counts and balance", "", "| modality | split | real | ai | ai share | flag |", "|---|---|---|---|---|---|"]
    cnt = collections.Counter((r["modality"], r["split"], r["label"]) for r in rows)
    for m, s in sorted({(r["modality"], r["split"]) for r in rows}):
        real, ai = cnt[(m, s, "real")], cnt[(m, s, "ai")]
        share = ai / max(real + ai, 1)
        L.append(f"| {m} | {s} | {real} | {ai} | {share:.0%} | {'IMBALANCED' if not 0.4 <= share <= 0.6 else ''} |")
    gens = collections.Counter((r["modality"], r["label"], r["generator_or_tool"] or "-") for r in rows)
    L += ["", "Per generator / tool:", ""] + [f"- {m} {l} {g}: {n}" for (m, l, g), n in sorted(gens.items())] + [""]

    dup = [ids for ids in hashes.values() if len(ids) > 1]
    near, items = [], [(i, f["dhash"]) for i, f in feats.items() if "dhash" in f]
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            if bin(items[a][1] ^ items[b][1]).count("1") <= 4:
                near.append((items[a][0], items[b][0]))
    L += ["## 3. Duplicates", "", f"Exact duplicates: {len(dup)} groups" + "".join(f"\n- {g}" for g in dup),
          f"Near duplicates (dHash distance <= 4): {len(near)} pairs" + "".join(f"\n- {a} ~ {b}" for a, b in near[:50]), ""]

    leaks = leakage(rows)
    L += ["## 4. Split leakage", "", "No group_id in both dev and test." if not leaks else "LEAKS: " + ", ".join(leaks), ""]

    L += ["## 5. Shortcut check (real vs ai must not differ in trivial ways)", ""]
    for m in sorted({r["modality"] for r in rows}):
        keys = sorted({k for r in rows if r["modality"] == m and r["id"] in feats for k in feats[r["id"]] if k != "dhash"})
        L += [f"### {m}", "", "| feature | real | ai | AUC of feature alone | flag |", "|---|---|---|---|---|"]
        for k in keys:
            v = {lab: [feats[r["id"]].get(k) for r in rows if r["modality"] == m and r["label"] == lab and r["id"] in feats]
                 for lab in ("real", "ai")}
            a = feature_auc(v["real"], v["ai"])
            flag = "SHORTCUT" if a is not None and abs(a - 0.5) >= 0.2 else ""
            L.append(f"| {k} | {describe(v['real'])} | {describe(v['ai'])} | {'-' if a is None else f'{a:.2f}'} | {flag} |")
        L.append("")
    L.append("Read this table: a feature whose AUC alone is far from 0.5 (flag SHORTCUT: <= 0.30 or >= 0.70) separates the "
             "classes by itself. A detector could score well by learning it instead of real AI traces. Mitigate by matching "
             "(evaluation condition: resize + re-encode, plan 7.3b) and report results per condition.\n")

    rnd, L2 = random.Random(42), ["## 6. Label sanity samples (20 per class per modality)", ""]
    for m in sorted({r["modality"] for r in rows}):
        for lab in ("real", "ai"):
            pick = [r for r in rows if r["modality"] == m and r["label"] == lab and r["id"] in feats]
            pick = rnd.sample(pick, min(20, len(pick)))
            imgs = [previews[r["id"]] for r in pick if previews.get(r["id"]) is not None]
            if imgs:
                name = f"previews/{m}_{lab}.jpg"
                sheet(imgs, os.path.join(REPORTS, name))
                L2.append(f"- {m} / {lab}: contact sheet `reports/{name}` ({len(imgs)} items: {', '.join(r['id'] for r in pick)})")
            elif m == "text":
                L2 += [f"- text / {lab} `{r['id']}`: " + open(os.path.join(DATA, r["path"]), encoding="utf-8").read()[:200].replace("\n", " ") + "..." for r in pick]
            else:
                L2 += [f"- {m} / {lab}: listen to " + ", ".join(f"`data/{r['path']}`" for r in pick)]
    L += L2 + ["", "## 8. Hash lock", "", f"SHA-256 of manifest.csv: `{manifest_hash()}`",
               "", "Approval: Rushi runs `python tools/approve_dataset.py` after reviewing this report."]
    with open(os.path.join(REPORTS, "dataset_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:3]), f"\nproblems {len(problems)}, corrupt {len(corrupt)}, dup {len(dup)}, near {len(near)}, leaks {len(leaks)}")
    print("Report: reports/dataset_report.md")


if __name__ == "__main__":
    main()
