"""Train and test the text head (text_ssl.py) on real internet data.
Authorised by Rushi in chat on 2026-12-22 ("train, test from the internet"); this does not touch DATASET_APPROVED.txt.

Data (downloaded to D:\\Downloads\\LiveLens_app_v2\\train_data\\text, not in git):
  raid      = liamdugan/raid @ 865cac74 train.csv (MIT): 11 LLMs (GPT-2 .. GPT-4, Llama-2, Mistral, MPT, Cohere),
              8 domains, 11 adversarial attacks. Each human text is paired with ONE random AI text generated from the
              same title (same source_id); both are cropped to the same random length (40-300 words), so length and topic
              carry no signal. Splits are group-disjoint by source_id.
  hape      = browndw/human-ai-parallel-corpus @ b514ff64 (MIT): human continuation vs GPT-4o / GPT-4o-mini /
              Llama-3 Instruct continuation of the same text (2024). Out-of-domain TEST only.
  textsight = textsightai/ai-text-detection-benchmark-2026 @ 423b1768 (CC BY-SA 4.0): pre-2022 Wikipedia + PMC papers
              (non-native authors) vs 2026 models (Claude Opus 5, Haiku 4.5, GPT-4.1, gpt-oss, Qwen). TEST only.
HC3 (training data of the v1 app model) is in none of these.

  python tools/train_text.py sample          # stream RAID csv, build passages -> items.jsonl  (~10 min, CPU)
  python tools/train_text.py ocr             # render held-out test passages, real Tesseract OCR (~10 min, CPU)
  python tools/train_text.py extract NAME    # encoder features for every item (NAME in text_ssl.ENCODERS)
  python tools/train_text.py baseline        # v1 app model scores for the test items
  python tools/train_text.py train           # all experiments, report, saves models/text_head.pt
"""
import glob
import hashlib
import json
import os
import random
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import text_ssl as T  # noqa: E402
from metrics import auc, eer  # noqa: E402
from tools.train_voice import predict, row, split_of  # noqa: E402

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data\text"
ITEMS = os.path.join(ROOT, "items.jsonl")
BASE = os.path.join(ROOT, "baseline_scores.json")  # v1 app model scores of the test items
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "text_training.md")
LMIN, LMAX = 40, 300
N_OCR = 600  # test pairs rendered and OCR'd for the real-OCR condition


def h01(s):
    return int(hashlib.sha1(s.encode()).hexdigest(), 16) % 10 ** 8 / 10 ** 8


def crop(words, n, rng):
    start = rng.randrange(0, len(words) - n + 1)
    return " ".join(words[start:start + n])


def crop_pair(a, b, key):
    """Same random length for both texts of a pair (so length is no clue); None if either is under LMIN words."""
    rng = random.Random(key)
    wa, wb = a.split(), b.split()
    n = min(rng.randint(LMIN, LMAX), len(wa), len(wb))
    return None if n < LMIN else (crop(wa, n, rng), crop(wb, n, rng))


CONFUSE = [("rn", "m"), ("m", "rn"), ("l", "1"), ("I", "l"), ("O", "0"), ("cl", "d"), ("li", "h"), (",", "."),
           ("'", "\u2019"), ("e", "c"), ("t", "f"), ("a", "o")]


def ocr_noise(text, rng):
    """Simulated Tesseract output: wrapped lines, hyphenated splits at line ends, a few character confusions,
    the odd stray symbol. Rates are kept low: real OCR of clean screen text is mostly right."""
    p = rng.uniform(0.005, 0.03)  # per-word chance of a character confusion
    words, out, line = text.split(), [], []
    width = rng.randint(6, 14)
    for w in words:
        if rng.random() < p:
            a, b = rng.choice(CONFUSE)
            if a in w:
                i = rng.choice([m.start() for m in re.finditer(re.escape(a), w)])
                w = w[:i] + b + w[i + len(a):]
        line.append(w)
        if len(line) >= width:
            if len(w) >= 7 and rng.random() < 0.3:  # hyphenate the last word across the line break
                k = rng.randint(3, len(w) - 3)
                line[-1] = w[:k] + "-"
                out.append(" ".join(line))
                line = [w[k:]]
            else:
                out.append(" ".join(line))
                line = []
            if rng.random() < 0.03:
                out.append(rng.choice(["|", "—", "»", "©", ""]))
    out.append(" ".join(line))
    return "\n".join(out)


# ---------------------------------------------------------------- sample
def stream_raid():
    import pyarrow.csv as pc

    f = os.path.join(ROOT, "raid", "train.csv")
    cols = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain", "generation"]
    r = pc.open_csv(f, read_options=pc.ReadOptions(block_size=64 << 20), parse_options=pc.ParseOptions(newlines_in_values=True),
                    convert_options=pc.ConvertOptions(include_columns=cols, column_types={c: "string" for c in cols}))
    n = 0
    for b in r:
        d = b.to_pydict()
        for i in range(b.num_rows):
            yield {c: d[c][i] for c in cols}
        n += b.num_rows
        print("raid rows", n, flush=True)


def sample():
    hum, ai, at_h, at_a = {}, {}, {}, {}

    def keep(dct, x):  # min-hash choice = a deterministic random pick per source, in one pass
        k = h01(x["id"])
        if x["source_id"] not in dct or k < dct[x["source_id"]][0]:
            dct[x["source_id"]] = (k, x)

    for x in stream_raid():
        if not x["generation"]:
            continue
        human, clean = x["model"] == "human", x["attack"] == "none"
        if clean:
            if human:
                hum[x["source_id"]] = (0, x)
            else:
                keep(ai, x)
        elif split_of("raid:" + x["source_id"]) == "test":  # attacked versions: test sources only
            keep(at_h if human else at_a, x)
    items = []

    def add(x, text, y, cond, sp):
        items.append({"ds": "raid", "id": x["id"], "group": "raid:" + x["source_id"], "y": y, "split": sp, "cond": cond,
                      "model": x["model"], "domain": x["domain"], "attack": x["attack"],
                      "decoding": f"{x['decoding']}/rp={x['repetition_penalty']}", "text": text})

    for s, (_, h) in sorted(hum.items()):
        if s not in ai:
            continue
        a, sp = ai[s][1], split_of("raid:" + s)
        pair = crop_pair(h["generation"], a["generation"], s)
        if not pair:
            continue
        rng = random.Random(s + "#ocr")
        for x, t, y in ((h, pair[0], 0), (a, pair[1], 1)):
            add(x, t, y, "clean", sp)
            add(x, ocr_noise(t, rng), y, "ocrsim", sp)
        if s in at_h and s in at_a:
            ap = crop_pair(at_h[s][1]["generation"], at_a[s][1]["generation"], s)
            if ap:
                add(at_h[s][1], ap[0], 0, "attacked", "test")
                add(at_a[s][1], ap[1], 1, "attacked", "test")
    items += hape_items() + textsight_items()
    with open(ITEMS, "w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            it["k"] = i
            f.write(json.dumps(it) + "\n")
    print("items", len(items))


def hape_items(n_docs=1500):
    import pyarrow.parquet as pq

    d = os.path.join(ROOT, "hape", "text_data")
    human = {r["doc_id"].split("@")[0]: r["text"] for r in pq.read_table(os.path.join(d, "hape-text_human-chunk-2.parquet")).to_pylist()}
    llm = {}
    for f in sorted(glob.glob(os.path.join(d, "hape-text_*.parquet"))):
        if "human" in f or "-Instruct" not in f and "gpt-4o" not in f:  # chat models only: what people paste on screen
            continue
        for r in pq.read_table(f).to_pylist():
            doc, model = r["doc_id"].split("@")
            llm.setdefault(doc, []).append((model, r["text"]))
    rng, out = random.Random(42), []
    for doc in rng.sample(sorted(set(human) & set(llm)), n_docs):
        model, t = rng.choice(sorted(llm[doc]))
        pair = crop_pair(human[doc], t, doc)
        if pair:
            for y, txt, m in ((0, pair[0], "human"), (1, pair[1], model)):
                out.append({"ds": "hape", "id": f"{doc}@{m}", "group": "hape:" + doc, "y": y, "split": "test", "cond": "clean",
                            "model": m, "domain": doc.split("_")[0], "attack": "none", "text": txt})
    return out


def textsight_items():
    out, d = [], os.path.join(ROOT, "textsight", "data")
    for f, y in (("ai_generated_2026-09-29", 1), ("human_wikipedia_pre2022", 0), ("human_pmc_ccby_nonanglophone", 0)):
        for r in map(json.loads, open(os.path.join(d, f + ".jsonl"), encoding="utf-8")):
            w = r["text"].split()
            if len(w) >= LMIN:
                out.append({"ds": "textsight", "id": r["id"], "group": "ts:" + r.get("topic", r["id"]), "y": y, "split": "test",
                            "cond": "clean", "model": r["source"], "domain": r.get("genre", f.split("_")[1]), "attack": "none",
                            "text": " ".join(w[:LMAX])})
    return out


# ---------------------------------------------------------------- real OCR
FONTS = ["arial.ttf", "times.ttf", "georgia.ttf", "calibri.ttf", "segoeui.ttf", "verdana.ttf"]


def render(text, rng, width=900):
    """Text as it might look on screen: a common font at 15-22 px, wrapped to the region width, dark on light."""
    from PIL import Image, ImageDraw, ImageFont

    fonts = [f for f in FONTS if os.path.exists(os.path.join(r"C:\Windows\Fonts", f))]
    font = ImageFont.truetype(os.path.join(r"C:\Windows\Fonts", rng.choice(fonts)), rng.randint(15, 22))
    lines, cur = [], ""
    for w in text.split():
        if font.getlength(cur + " " + w) > width - 40 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    lh = int(font.size * 1.45)
    bg = rng.choice([(255, 255, 255), (250, 250, 245), (240, 242, 245)])
    img = Image.new("RGB", (width, lh * len(lines) + 40), bg)
    dr = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        dr.text((20, 20 + i * lh), l, fill=rng.choice([(0, 0, 0), (30, 30, 30), (60, 60, 70)]), font=font)
    return img


def ocr():
    from concurrent.futures import ThreadPoolExecutor

    from livelens import ocr as tesseract

    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8")]
    test = [it for it in items if it["ds"] == "raid" and it["cond"] == "clean" and it["split"] == "test"]
    groups = sorted({it["group"] for it in test}, key=h01)[:N_OCR]
    pick = [it for it in test if it["group"] in set(groups)]

    def one(it):
        return tesseract(render(it["text"], random.Random(it["id"])))

    with ThreadPoolExecutor(6) as ex:
        texts = list(ex.map(one, pick))
    with open(ITEMS, "a", encoding="utf-8") as f:
        for i, (it, t) in enumerate(zip(pick, texts)):
            f.write(json.dumps(dict(it, cond="ocrreal", text=t, k=len(items) + i)) + "\n")
    print("ocr items", len(pick))


# ---------------------------------------------------------------- features
def load_items():
    return [json.loads(l) for l in open(ITEMS, encoding="utf-8")]


def feat_path(name):
    return os.path.join(ROOT, f"features_{name}.npy")


def extract(name, batch=32):
    items = load_items()
    order = sorted(range(len(items)), key=lambda i: len(items[i]["text"]))  # similar lengths per batch: less padding
    probe = T.embed(["probe text"], name)
    out = np.lib.format.open_memmap(feat_path(name), "w+", np.float16, (len(items),) + tuple(probe.shape[1:]))
    for j in range(0, len(order), batch):
        idx = order[j:j + batch]
        out[idx] = T.embed([items[i]["text"] for i in idx], name).numpy()
        if j % (batch * 100) == 0:
            print(name, j, len(order), flush=True)
    out.flush()
    print("features", out.shape)


def baseline():
    from scoring import detector, score_text

    det = detector("text")
    items = load_items()
    s = {it["k"]: score_text(it["text"], det) for it in items if it["split"] == "test"}
    json.dump(s, open(BASE, "w"))
    print("baseline", len(s))


# ---------------------------------------------------------------- train
def train_head(X, y, Xd, yd, epochs=30, lr=1e-3, wd=1e-2, seed=0):
    """BCE with class balancing; keeps the epoch with the best dev EER (voice recipe, sized from the features)."""
    torch.manual_seed(seed)
    dev = T.device()
    h = T.Head(layers=X.shape[1], dim=X.shape[2]).to(dev)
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
    del Xt
    return h.cpu().eval(), best


def main_train():
    items = load_items()
    a = lambda f: np.array([it.get(f, "") for it in items])
    y, ds, sp, cond, model, dom, grp = a("y").astype(int), a("ds"), a("split"), a("cond"), a("model"), a("domain"), a("group")
    raid = ds == "raid"
    trn = raid & (sp == "train") & np.isin(cond, ["clean", "ocrsim"])
    dvm = raid & (sp == "dev") & np.isin(cond, ["clean", "ocrsim"])
    base = {int(k): v for k, v in json.load(open(BASE)).items()}
    names = [n for n in T.ENCODERS if os.path.exists(feat_path(n))]
    feats = {n: np.load(feat_path(n), mmap_mode="r") for n in names}
    fin = lambda Z: np.nan_to_num(np.asarray(Z), nan=0.0, posinf=6e4, neginf=-6e4)  # features stored before embed() clamped fp16 overflow
    fit = lambda X, m, md=dvm: train_head(fin(X[m]), y[m], fin(X[md]), y[md])

    dev_eer = {}
    heads = {}
    for n in names:
        heads[n], dev_eer[n] = fit(feats[n], trn)
        print(n, "dev EER", dev_eer[n], flush=True)
    best = min(dev_eer, key=dev_eer.get)  # model choice on dev only
    X, h = feats[best], heads[best]
    s = np.full(len(items), np.nan)
    tst = sp == "test"
    s[tst] = predict(h, fin(X[tst]))
    sb = np.array([base.get(i, np.nan) for i in range(len(items))], dtype=float)

    hdr = ["| Model | Test set | n | AUC [95% CI, by group] | EER | FPR (human called AI) | FNR (AI missed) |", "|---|---|---|---|---|---|---|"]
    out = ["# Text detector training report", "",
           f"Frozen encoder + trained head (`text_ssl.py`). Encoders compared on RAID dev (EER, clean + simulated OCR): "
           + ", ".join(f"{n} {e:.1%}" for n, e in dev_eer.items()) + f" -> shipped **{best}**. "
           "RAID passages are human/AI twins from the same title, cropped to the same random 40-300 words; splits are "
           "group-disjoint by source_id. Trained on clean + simulated-OCR copies. v1 = current app model "
           "(Hello-SimpleAI/chatgpt-detector-roberta, HC3). Threshold 0.5 for FPR/FNR; EER is threshold-free. "
           "Test sets were scored once, after the choice.", "",
           "Data (pinned): liamdugan/raid @ 865cac74 train.csv (MIT); browndw/human-ai-parallel-corpus @ b514ff64 (MIT); "
           "textsightai/ai-text-detection-benchmark-2026 @ 423b1768 (CC BY-SA 4.0). Encoders: "
           + "; ".join(f"{v[0]} @ {v[1][:8]} ({v[2]})" for v in T.ENCODERS.values()) + ". HC3 is not used anywhere. "
           "Real-OCR condition: held-out passages rendered (Arial/Times/Georgia/Calibri/Segoe/Verdana, 15-22 px) and read "
           "back with Tesseract via `livelens.ocr`, i.e. the app's own OCR call.", "", "## Main results", ""] + hdr

    def both(label, m):
        k = m & ~np.isnan(sb)  # v1 returns None under 40 words after OCR; compare on the same passages
        for mn, sc in ((best, s), ("v1 (app now)", sb)):
            if len(set(y[k])) == 2:
                out.append(f"| {mn} | " + row(label, y[k], sc[k], grp[k])[2:])

    both("RAID held-out, clean", raid & tst & (cond == "clean"))
    both("RAID held-out, simulated OCR noise", raid & tst & (cond == "ocrsim"))
    both("RAID held-out, **real Tesseract OCR** of rendered text", raid & tst & (cond == "ocrreal"))
    both("RAID held-out, adversarial attacks (11 kinds)", raid & tst & (cond == "attacked"))
    both("**OOD HAP-E** (GPT-4o, 4o-mini, Llama-3 Instruct, 2024)", ds == "hape")
    both("**OOD TextSight 2026** (Claude Opus 5, GPT-4.1, Qwen, ...)", ds == "textsight")

    # leave-one-out: retrain without one LLM / domain, test on it (held-out test sources only, clean)
    out += ["", "## Leave-one-out (retrained without it; tested on held-out sources of it, clean)", ""] + hdr
    for field, vals, label in ((model, sorted(set(model[raid & (y == 1)])), "LLM"), (dom, sorted(set(dom[raid])), "domain")):
        for v in vals:
            if label == "LLM":
                tr, te = trn & ~((model == v) & (y == 1)), raid & tst & (cond == "clean") & ((model == v) | (y == 0))
            else:
                tr, te = trn & (dom != v), raid & tst & (cond == "clean") & (dom == v)
            hv, _ = fit(X, tr, dvm & (field != v) if label == "domain" else dvm & ~((model == v) & (y == 1)))
            out.append(f"| {best} | " + row(f"unseen {label}: {v}", y[te], predict(hv, fin(X[te])), grp[te])[2:])
            k = te & ~np.isnan(sb)
            out.append("| v1 (app now) | " + row(f"same set: {v}", y[k], sb[k], grp[k])[2:])
            print(label, v, flush=True)

    out += ["", "## Shipped model: share called AI at 0.5, per source", "", "| Test set | Source | n | called AI (new) | called AI (v1) |", "|---|---|---|---|---|"]
    for setname, m in (("RAID clean", raid & tst & (cond == "clean")), ("RAID attacked", raid & tst & (cond == "attacked")),
                       ("HAP-E", ds == "hape"), ("TextSight", ds == "textsight")):
        field = a("attack") if setname == "RAID attacked" else model
        for v in sorted(set(field[m])):
            k = m & (field == v)
            kb = k & ~np.isnan(sb)
            out.append(f"| {setname} | {v} | {int(k.sum())} | {np.mean(s[k] > 0.5):.1%} | {np.mean(sb[kb] > 0.5):.1%} |")
    w = torch.softmax(h.w.detach(), 0).numpy()
    out += ["", "Layer weights (top 5, index into every-2nd hidden state): " + ", ".join(f"{i * T.LAYER_STEP} {w[i]:.2f}" for i in np.argsort(-w)[:5]),
            f"Passages train/dev/test (RAID clean): {int((trn & (cond == 'clean')).sum())}/{int((dvm & (cond == 'clean')).sum())}/"
            f"{int((raid & tst & (cond == 'clean')).sum())}."]
    torch.save({"config": {"layers": X.shape[1], "dim": X.shape[2], "hidden": 256, "drop": 0.3}, "state": h.state_dict(),
                "encoder_name": best, "encoder": T.ENCODERS[best][0], "revision": T.ENCODERS[best][1], "dev_eer": dev_eer[best]}, T.HEAD)
    open(REPORT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    cmd = sys.argv[1]
    {"sample": sample, "ocr": ocr, "baseline": baseline, "train": main_train}.get(cmd, lambda: extract(sys.argv[2]))()
