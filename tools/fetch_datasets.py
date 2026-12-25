"""Fetch small, reproducible subsets of the candidate datasets into data/raw and write data/manifest.csv.
Uses the Hugging Face dataset-viewer row API, so only the chosen samples are downloaded (no multi-GB shards).
This prepares data for Rushi's review (Gate A). It does NOT approve anything; nothing is evaluated before approval.

Sources (checked 2026-12-22, see docs/datasets.md):
  image  ComplexDataLab/OpenFake, config core, split test        CC BY-NC 4.0
  text   liamdugan/raid, split train, attack == none              MIT
  voice  SpeechAntiSpoofingBenchmarks/InTheWild, split test       Apache-2.0 (original: Mueller et al. 2022)
Usage: python tools/fetch_datasets.py [image|text|voice ...]"""
import csv
import datetime
import hashlib
import json
import os
import random
import sys
import time
import urllib.parse

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dataset import COLUMNS, MANIFEST  # noqa: E402

API = "https://datasets-server.huggingface.co"
RAW = os.path.join(os.path.dirname(MANIFEST), "raw")
SEED, DEV = 42, 0.4
N = {"image": 200, "text": 200, "voice": 200}  # per class
TODAY = datetime.date.today().isoformat()


def get(path, **params):
    for attempt in range(6):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=180)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:  # the viewer is sometimes slow on large tables; retry
            err = str(e)
        time.sleep(5 * (attempt + 1))  # dataset viewer rate-limits; back off
    raise RuntimeError(f"{path} failed after retries: {err}")


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with open(dest + ".part", "wb") as f:
                f.write(r.content)
            os.replace(dest + ".part", dest)
            return
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def row(i, modality, path, label, source, gen, lic, group, length="", notes=""):
    return dict(id=i, modality=modality, path=path, label=label, source=source, generator_or_tool=gen, license=lic,
                date_added=TODAY, split="", group_id=group, duration_or_length=length, notes=notes)


def assign_splits(rows):
    """Whole groups go to dev (~40%) or test, so no group_id is in both."""
    groups = sorted({r["group_id"] for r in rows})
    random.Random(SEED).shuffle(groups)
    dev = set(groups[: round(len(groups) * DEV)])
    for r in rows:
        r["split"] = "dev" if r["group_id"] in dev else "test"
    return rows


def fetch_image(config="core", prefix="img"):
    """config core: modern generators, per-generator labels, reals from DOCCI/ImageNet (content differs from fakes).
    config reddit: AI-art subreddits vs photography subreddits; closer content, platform compression, no generator."""
    ds, total = "ComplexDataLab/OpenFake", get("rows", dataset="ComplexDataLab/OpenFake", config=config, split="test",
                                                offset=0, length=1)["num_rows_total"]
    rng, out, per_gen, seen = random.Random(SEED), {"real": [], "ai": []}, {}, set()
    cap = 20 if config == "core" else N["image"]  # core: at most 20 per generator, so many generators are covered
    while min(len(out["real"]), len(out["ai"])) < N["image"]:
        off = rng.randrange(0, total - 100)
        for r in get("rows", dataset=ds, config=config, split="test", offset=off, length=100)["rows"]:
            x, idx = r["row"], r["row_idx"]
            lab = "real" if x["label"] == "real" else "ai"
            if idx in seen or len(out[lab]) >= N["image"] or (lab == "ai" and per_gen.get(x["model"], 0) >= cap):
                continue
            seen.add(idx)
            per_gen[x["model"]] = per_gen.get(x["model"], 0) + (lab == "ai")
            out[lab].append((idx, x))
    rows = []
    for lab, items in out.items():
        for idx, x in items:
            rel = f"raw/image/openfake_{config}_{idx}" if config != "core" else f"raw/image/openfake_{idx}"
            r = requests.get(x["image"]["src"], timeout=120)
            r.raise_for_status()
            ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(r.headers.get("content-type", "").split(";")[0], ".jpg")
            os.makedirs(os.path.join(RAW, "image"), exist_ok=True)
            with open(os.path.join(os.path.dirname(MANIFEST), rel + ext), "wb") as f:
                f.write(r.content)
            group = "prompt_" + hashlib.sha1((x.get("prompt") or str(idx)).encode()).hexdigest()[:12]
            rows.append(row(f"{prefix}_{idx}", "image", rel + ext, lab, f"{ds} {config}/test row {idx}", x["model"],
                            "CC BY-NC 4.0 (OpenFake)", group, notes=f"type={x['type']}; release={x['release_date']}"))
    return rows


def fetch_text():
    """200 human texts + for each, one AI text generated from the same title (same source_id), so topic is matched."""
    ds, base = "liamdugan/raid", dict(dataset="liamdugan/raid", config="raid", split="train")
    where_h = "\"attack\"='none' AND \"model\"='human'"  # train split = the 8 English domains (code/cs/de are in 'extra')
    total = get("filter", where=where_h, offset=0, length=1, **base)["num_rows_total"]
    rng, humans = random.Random(SEED), {}
    while len(humans) < N["text"] + 40:  # spare: a few sources may have no clean AI twin
        for r in get("filter", where=where_h, offset=rng.randrange(0, total - 100), length=100, **base)["rows"]:
            humans.setdefault(r["row"]["source_id"], r["row"])
    srcs, rows = list(humans), []
    for i in range(0, len(srcs), 20):
        if len(rows) >= 2 * N["text"]:
            break
        ids = " OR ".join(f"\"source_id\"='{s}'" for s in srcs[i:i + 20])
        twins = {}
        for r in get("filter", where=f"({ids}) AND \"attack\"='none' AND \"model\"!='human'", offset=0, length=100, **base)["rows"]:
            twins.setdefault(r["row"]["source_id"], []).append(r["row"])
        for s in srcs[i:i + 20]:
            if s not in twins or len(rows) >= 2 * N["text"]:
                continue
            h, a = humans[s], rng.choice(twins[s])
            for lab, x in (("real", h), ("ai", a)):
                rel = f"raw/text/{x['id']}.txt"
                os.makedirs(os.path.join(RAW, "text"), exist_ok=True)
                with open(os.path.join(os.path.dirname(MANIFEST), rel), "w", encoding="utf-8") as f:
                    f.write(x["generation"])
                gen = "" if lab == "real" else f"{x['model']} ({x['decoding']}, rep_penalty={x['repetition_penalty']})"
                rows.append(row(f"txt_{x['id'][:8]}", "text", rel, lab, f"{ds} train", gen, "MIT (RAID)", f"src_{s[:8]}",
                                length=str(len(x["generation"].split())), notes=f"domain={x['domain']}"))
        print(f"  text {len(rows)}", flush=True)
    return rows


def fetch_voice():
    ds, base = "SpeechAntiSpoofingBenchmarks/InTheWild", dict(dataset="SpeechAntiSpoofingBenchmarks/InTheWild", config="default", split="test")
    total = get("rows", offset=0, length=1, **base)["num_rows_total"]
    rng, out, seen = random.Random(SEED), {"real": [], "ai": []}, set()
    while min(len(out["real"]), len(out["ai"])) < N["voice"]:
        for r in get("rows", offset=rng.randrange(0, total - 100), length=100, **base)["rows"]:
            x, idx = r["row"], r["row_idx"]
            lab = "real" if x["label"] == 0 else "ai"
            if idx in seen or len(out[lab]) >= N["voice"]:
                continue
            seen.add(idx)
            out[lab].append((idx, x))
    rows = []
    for lab, items in out.items():
        for idx, x in items:
            notes = json.loads(x["notes"])
            rel = f"raw/voice/itw_{idx}.wav"
            download(x["audio"][0]["src"], os.path.join(os.path.dirname(MANIFEST), rel))
            spk = notes["speaker"]
            rows.append(row(f"itw_{idx}", "voice", rel, lab, f"{ds} test {notes['utterance_id']}",
                            "" if lab == "real" else "unknown TTS/VC (in-the-wild)", "Apache-2.0 (mirror); original In-the-Wild",
                            "spk_" + urllib.parse.quote(spk.replace(" ", "_")),
                            notes=f"speaker={spk}; public figure, published research dataset, no private individuals"))
    return rows


def fetch_image_reddit():
    return fetch_image("reddit", "rdt")


PREFIX = {"text": "txt_", "voice": "itw_", "image": "img_", "image_reddit": "rdt_"}  # id prefix of each subset


def main(which):
    old = []
    if os.path.exists(MANIFEST):
        with open(MANIFEST, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if not any(r["id"].startswith(PREFIX[m]) for m in which)]
    new = []
    for m in which:
        print(f"fetching {m} ...", flush=True)
        rs = assign_splits(globals()[f"fetch_{m}"]())
        print(f"  {m}: {len(rs)} samples", flush=True)
        new += rs
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(sorted(old + new, key=lambda r: (r["modality"], r["id"])))
    print(f"wrote {MANIFEST}: {len(old) + len(new)} rows")


if __name__ == "__main__":
    main(sys.argv[1:] or ["text", "voice", "image"])
