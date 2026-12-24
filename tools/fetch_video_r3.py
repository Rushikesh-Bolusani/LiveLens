"""Round 3 video data: more varied REAL video (CGI, cartoons, games, screen recordings, YouTube footage) and more AI
video from generators not yet covered. Only a 2 s piece of each clip is streamed (ffmpeg range reads) or, inside a zip,
only the chosen members are read; nothing whole is downloaded. Everything goes to D: (C: is full).
Authorised by Rushi in chat on 2026-12-24 ("the video and audios are not soo accurate train it first"); this does not
touch DATASET_APPROVED.txt.

  aigvd    AIGVDBench/AIGVDBench @ bf48acaa (CC BY 4.0). Real.zip: N_REAL more real YouTube clips; for each, K_PAIR
           AI versions of the SAME clip from the open-source T2V / I2V / V2V zips (made from its caption or first
           frame), so real and AI share content; plus PER_CS clips from each closed-source zip.
  rapidata Rapidata (Apache-2.0 / CC BY 4.0, see each repo): more of the moonvalley-marey pool (up to POOL_PER_MODEL
           per model), image-to-video-human-preference-seedance-1-pro (Hailuo 02, Seedance 1 Pro i2v, Marey i2v) and
           image-to-video-physics-human-feedback-benchmark (2026 generators: Kling 2.6/3.0, Seedance 2.0/2.5,
           Wan 2.5-3.0, Veo 3.1 Fast, Grok, Gemini, MiniMax H3, Cosmos, ...).
  archive  archive.org items whose uploader-stated licence is public domain / CC0 / CC BY / CC BY-SA (no NC, no ND):
           pre-1960 cartoons, Blender / 3D animation, gameplay, screencasts; items added before 2022 only (before
           AI video was common). Up to 2 pieces per item at random offsets.

  python -I tools/fetch_video_r3.py aigvd | rapidata | archive
Each source writes <OUT>/<source>/manifest.jsonl: one line per clip with file, label, generator, group, source, licence.
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

OUT = r"D:\Downloads\LiveLens_app_v2\train_data\video_r3"
AIGVD = ("AIGVDBench/AIGVDBench", "bf48acaa4920990af3dd2a511ea88e63354df305")
N_REAL, K_PAIR, PER_CS, POOL_PER_MODEL, PER_PHYS = 500, 2, 40, 60, 30
CLIP_S, WORKERS = 2.0, 6
ARCHIVE_WORKERS = 24  # archive.org gives ~30 KB/s per connection: many slow connections at once
UA = {"User-Agent": "dataset-fetch/0.1"}
_lock = threading.Lock()


def retry(f, *a, tries=5):
    for t in range(tries):
        try:
            return f(*a)
        except Exception as e:
            print("retry", t, type(e).__name__, str(e)[:120], flush=True)
            time.sleep(min(60, 5 * (t + 1)))
    raise RuntimeError("gave up")


def log(src, row):
    with _lock, open(os.path.join(OUT, src, "manifest.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def done_files(src):
    p = os.path.join(OUT, src, "manifest.jsonl")
    return {json.loads(l)["file"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else set()


def clip(url, dst, start=0.0):
    """CLIP_S seconds from `start`, stream copy (no re-encode); .mkv holds any codec."""
    tmp = dst + ".part.mkv"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-rw_timeout", "60000000", "-ss", f"{start:.2f}",
                    "-i", url, "-t", str(CLIP_S), "-an", "-sn", "-dn", "-map", "0:v:0", "-c:v", "copy", "-y", tmp],
                   check=True, timeout=600)
    if os.path.getsize(tmp) < 2000:
        os.remove(tmp)
        raise RuntimeError("empty clip")
    os.replace(tmp, dst)


def run(jobs, fn, workers=WORKERS):
    def safe(j):
        try:
            retry(fn, j)
        except Exception as e:
            print("skip", str(j)[:120], e, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(safe, jobs)):
            if i % 20 == 0:
                print("done", i + 1, len(jobs), flush=True)


def yt_id(name):
    """'videos/pCSAdeg-M1E_4_21to171.mp4' -> 'pCSAdeg-M1E' (several clips can come from one YouTube video)."""
    return re.sub(r"_\d+_\d+to\d+$", "", os.path.basename(name).rsplit(".", 1)[0])


assert yt_id("videos/pCSAdeg-M1E_4_21to171.mp4") == "pCSAdeg-M1E" and yt_id("videos/a_b_1_0to9.mp4") == "a_b"


def aigvd():
    from huggingface_hub import HfApi, HfFileSystem

    src = "aigvd"
    d = os.path.join(OUT, src)
    os.makedirs(os.path.join(d, "index"), exist_ok=True)
    base = f"datasets/{AIGVD[0]}@{AIGVD[1]}/"
    zips = sorted(s.rfilename for s in HfApi().dataset_info(AIGVD[0], revision=AIGVD[1]).siblings if s.rfilename.endswith(".zip"))

    def index(z):
        p = os.path.join(d, "index", z.replace("/", "__") + ".json")
        if not os.path.exists(p):
            names = zipfile.ZipFile(retry(lambda: HfFileSystem().open(base + z, block_size=2 ** 18))).namelist()
            json.dump([n for n in names if n.lower().endswith((".mp4", ".webm", ".mov", ".avi", ".mkv"))], open(p, "w"))
        return json.load(open(p))

    idx = {z: set(index(z)) for z in zips}
    print({z: len(v) for z, v in idx.items()}, flush=True)
    old = {os.path.basename(n).split("__", 1)[-1] for n in os.listdir(os.path.join(os.path.dirname(OUT), "aigvd_real"))}
    real_z = next(z for z in zips if z.endswith("Real.zip"))
    names = sorted(n for n in idx[real_z] if os.path.basename(n) not in old)
    pick = random.Random(31).sample(names, N_REAL)
    rng = random.Random(32)
    paired = [z for z in zips if "/OpenSource/" in z]
    jobs = []
    for n in pick:
        jobs.append((real_z, n, 0, "real", "yt:" + yt_id(n)))
        have = [z for z in paired if n in idx[z]]
        for z in rng.sample(have, min(K_PAIR, len(have))):
            jobs.append((z, n, 1, "aigvd-" + "-".join(z.split("/")[-2:]).removesuffix(".zip"), "yt:" + yt_id(n)))
    for z in (z for z in zips if "/ClosedSource/" in z):
        for n in random.Random(z).sample(sorted(idx[z]), min(PER_CS, len(idx[z]))):
            jobs.append((z, n, 1, "aigvd-" + os.path.basename(z).removesuffix(".zip"), "cs:" + os.path.basename(n).rsplit(".", 1)[0]))
    random.Random(33).shuffle(jobs)
    have_files, local = done_files(src), threading.local()

    def one(j):
        z, n, y, gen, group = j
        f = os.path.join(src, (z.split("/")[-2] + "__" + os.path.basename(z)[:-4] + "__" + n.replace("/", "__")))
        if f in have_files:
            return
        zs = local.__dict__.setdefault("z", {})
        try:
            if z not in zs:
                zs[z] = zipfile.ZipFile(HfFileSystem(skip_instance_cache=True).open(base + z, block_size=2 ** 20))
            data = zs[z].open(n).read()
        except Exception:
            zs.pop(z, None)
            raise
        open(os.path.join(OUT, f), "wb").write(data)
        log(src, {"file": f, "y": y, "gen": gen, "group": group, "source": f"{AIGVD[0]}@{AIGVD[1][:8]}/{z}", "licence": "CC BY 4.0"})

    run(jobs, one)


def rapidata():
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

    import pyarrow.parquet as pq

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from tools.fetch_new_av import model_of

    src = "rapidata"
    os.makedirs(os.path.join(OUT, src), exist_ok=True)
    api, jobs = HfApi(), []
    old = set(os.listdir(os.path.join(os.path.dirname(OUT), "rapidata", "pool")))
    # 1) more of the marey pool (text-to-video, 1 s in: same as round 2's clips from 0 s)
    repo = "Rapidata/text-2-video-human-preferences-moonvalley-marey"
    info = retry(api.dataset_info, repo)
    by = {}
    for v in sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".mp4")):
        by.setdefault(model_of(os.path.basename(v))[0], []).append(v)
    rng = random.Random(41)
    for model, vs in sorted(by.items()):
        new = [v for v in vs if os.path.basename(v) not in old]
        n_old = len(vs) - len(new)
        for v in rng.sample(new, max(0, min(POOL_PER_MODEL - n_old, len(new)))):
            jobs.append((hf_hub_url(repo, v, repo_type="dataset", revision=info.sha), model, "rd:" + model_of(os.path.basename(v))[1],
                         f"{repo}@{info.sha[:8]}", "Apache-2.0", 0.0, os.path.basename(v)))
    # 2) image-to-video: Hailuo 02 / Seedance 1 Pro / Marey; start 1 s in (frame 0 is the real input picture)
    repo = "Rapidata/image-to-video-human-preference-seedance-1-pro"
    info = retry(api.dataset_info, repo)
    for v in sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".mp4")):
        model, rest = v.split("/")[1], os.path.basename(v)[:-4]
        prompt = re.sub(r"_ui$", "", rest[len(model) + 1:])  # same input picture across models -> same group
        jobs.append((hf_hub_url(repo, v, repo_type="dataset", revision=info.sha), model + "-i2v", "i2v:" + prompt,
                     f"{repo}@{info.sha[:8]}", "Apache-2.0", 1.0, "i2v__" + os.path.basename(v)))
    # 3) physics benchmark (2026 generators, image-to-video): video URLs on assets.rapidata.ai, model named per row
    repo = "Rapidata/image-to-video-physics-human-feedback-benchmark"
    info = retry(api.dataset_info, repo)
    seen, per = set(), {}
    rows = []
    for f in sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet")):
        p = retry(lambda: hf_hub_download(repo, f, repo_type="dataset", revision=info.sha))
        rows += pq.read_table(p, columns=["prompt", "video1", "video2", "model1", "model2"]).to_pylist()
    rng = random.Random(42)
    rng.shuffle(rows)
    for r in rows:
        for k in "12":
            url, model = r["video" + k], r["model" + k]
            if not url or url in seen or not url.endswith(".mp4"):
                continue
            seen.add(url)
            m = re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")
            if per.get(m, 0) >= PER_PHYS:
                continue
            per[m] = per.get(m, 0) + 1
            jobs.append((url, "phys-" + m, "phys:" + hashlib.sha1(r["prompt"].encode()).hexdigest()[:12],
                         f"{repo}@{info.sha[:8]}", "CC BY 4.0", 1.0, "phys__" + os.path.basename(url)))
    print("physics models", per, flush=True)
    have = done_files(src)

    def one(j):
        url, gen, group, source, lic, start, name = j
        f = os.path.join(src, name.rsplit(".", 1)[0] + ".mkv")
        if f in have:
            return
        clip(url, os.path.join(OUT, f), start)
        log(src, {"file": f, "y": int("real-footage" not in gen), "gen": gen, "group": group, "source": source, "licence": lic, "url": url})

    random.Random(43).shuffle(jobs)
    run(jobs, one)


ARCHIVE = {  # kind: (query, max items). Licences: uploader-stated on the item page (licenseurl), recorded per clip.
    "cartoon": ("collection:animationandcartoons AND mediatype:movies AND licenseurl:*publicdomain* AND date:[1900-01-01 TO 1959-12-31]", 220),
    "animation3d": ("mediatype:movies AND subject:(blender OR \"3d animation\" OR cgi OR \"computer animation\") AND addeddate:[2000-01-01 TO 2021-12-31]", 220),
    "gameplay": ("mediatype:movies AND subject:(gameplay OR \"let's play\" OR \"video game\") AND addeddate:[2000-01-01 TO 2021-12-31]", 220),
    "screencast": ("mediatype:movies AND subject:(screencast OR tutorial OR \"screen recording\") AND addeddate:[2000-01-01 TO 2021-12-31]", 160),
}
OK_LIC = re.compile(r"publicdomain|/licenses/by/|/licenses/by-sa/")


def archive():
    src = "archive"
    os.makedirs(os.path.join(OUT, src), exist_ok=True)

    def get(u):
        return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60))

    items = []
    for kind, (q, n) in ARCHIVE.items():
        u = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(
            {"q": q, "fl[]": ["identifier", "licenseurl", "title"], "rows": 3000, "output": "json"}, doseq=True)
        docs = [x for x in retry(get, u)["response"]["docs"] if OK_LIC.search(x.get("licenseurl") or "")]
        random.Random(kind).shuffle(docs)
        items += [(kind, x) for x in docs[:n]]
        print(kind, len(docs), "eligible", flush=True)
    have = done_files(src)
    rng = random.Random(51)

    def one(j):
        kind, x = j
        ident = x["identifier"]
        if any(f.startswith(os.path.join(src, ident + "__")) for f in have):
            return
        md = get("https://archive.org/metadata/" + urllib.parse.quote(ident))
        vids = [f for f in md.get("files", []) if f["name"].lower().endswith((".mp4", ".webm", ".ogv", ".mkv"))
                and float(f.get("length") or 0) > 8]
        if not vids:
            return
        vids.sort(key=lambda f: (f["name"].lower().endswith(".mp4") is False, "512kb" in f["name"].lower(), f["name"]))
        f0 = vids[0]
        dur = float(f0["length"])
        url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(f0['name'])}"
        for k in range(2 if dur > 30 else 1):
            start = rng.uniform(0.05, 0.9) * dur
            f = os.path.join(src, f"{ident}__{k}.mkv")
            clip(url, os.path.join(OUT, f), start)
            log(src, {"file": f, "y": 0, "gen": "real-" + kind, "group": "ia:" + ident, "source": "archive.org/details/" + ident,
                      "licence": x["licenseurl"], "title": str(x.get("title"))[:120], "start": round(start, 1)})

    run(items, one, ARCHIVE_WORKERS)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    os.makedirs(OUT, exist_ok=True)
    {"aigvd": aigvd, "rapidata": rapidata, "archive": archive}[sys.argv[1]]()
