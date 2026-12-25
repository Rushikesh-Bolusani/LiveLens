"""Round 4 video data: re-fetch a subset of the round 1-2 sources (their raw clips were deleted on 2026-12-25) so every
source, real AND AI, can be shown to the head through the same player / screen look as round 3. Only the first ~2 s
of a clip is streamed (ffmpeg range reads) or only the chosen zip members are read. Everything goes to D:.
Authorised by Rushi in chat on 2026-12-25 ("The model needs video and audio training instead, because it is giving
wrong readings", "dont ask me anything, just do it"); this does not touch DATASET_APPROVED.txt.

  gb        l8cv/GenBuster-Bench @ 68e41ab5 (MIT): every id real + id fake + wild clip, OOD_N of the ood fakes.
  genvideo  sshaiton/GenVideo-50k-shard @ 09c58bfe (MIT): shard GV_SHARD, streamed (real + 10 generators).
  aigvd     AIGVDBench/AIGVDBench @ bf48acaa (CC BY 4.0) Real.zip: the 200 round-2 real clips again.
  rapidata  Rapidata text-2-video moonvalley-marey / veo3.1 (Apache-2.0): the 342 round-2 pool clips again, 2 s.

  python -I tools/fetch_video_r4.py gb | genvideo | aigvd | rapidata
Each source writes <OUT>/<source>/manifest.jsonl (file, y, gen, vid = the key the round 1-2 features use, licence).
"""
import json
import os
import random
import sys
import tarfile
import threading
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools import fetch_video_r3 as R3  # noqa: E402  retry / clip / run

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data"
OUT = os.path.join(ROOT, "video_r4")
GB = ("l8cv/GenBuster-Bench", "68e41ab55726013f1c7455980180114302196c23")
GV = ("sshaiton/GenVideo-50k-shard", "09c58bfe1567aea6b2a34588e1d3be76b2c1e987")
OOD_N, GV_SHARD = 300, 0
_lock = threading.Lock()


def log(src, row):
    with _lock, open(os.path.join(OUT, src, "manifest.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def done(src):
    p = os.path.join(OUT, src, "manifest.jsonl")
    return {json.loads(l)["file"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else set()


def zip_members(src, repo, rev, path, names, row_of):
    """Read the listed members of a remote zip (range requests), one ZipFile per thread."""
    from huggingface_hub import HfFileSystem

    url, have, local = f"datasets/{repo}@{rev}/{path}", done(src), threading.local()

    def one(n):
        f = os.path.join(src, n.replace("/", "__"))
        if f in have:
            return
        if not hasattr(local, "z"):
            local.z = zipfile.ZipFile(HfFileSystem(skip_instance_cache=True).open(url, block_size=2 ** 20))
        try:
            data = local.z.open(n).read()
        except Exception:
            del local.z
            raise
        open(os.path.join(OUT, f), "wb").write(data)
        log(src, dict(row_of(n), file=f))

    R3.run(names, one)


def gb():
    from huggingface_hub import HfFileSystem

    url = f"datasets/{GB[0]}@{GB[1]}/GenBuster-Bench.zip"
    names = [n for n in zipfile.ZipFile(R3.retry(lambda: HfFileSystem().open(url, block_size=2 ** 18))).namelist() if n.endswith(".mp4")]
    parts = lambda n: n.split("/")
    ood = sorted(n for n in names if parts(n)[1] == "ood")
    rng = random.Random(62)
    real, fake = ([n for n in names if parts(n)[1] == "id" and parts(n)[2] == c] for c in ("real", "fake"))
    rng.shuffle(real), rng.shuffle(fake)
    # id real and fake alternate first (a slow line still gets both classes), then wild, then part of ood
    pick = [n for pair in zip(real, fake) for n in pair] + [n for n in names if parts(n)[1] == "wild"]
    pick += random.Random(61).sample(ood, min(OOD_N, len(ood)))

    def row(n):  # same keys as train_video.extract_genbuster
        p = parts(n)
        k = next(j for j, q in enumerate(p) if q in ("real", "fake"))
        return {"vid": "gb:" + n, "y": int(p[k] == "fake"), "subset": p[k - 1], "licence": "MIT",
                "gen": "real" if p[k] == "real" else (p[k + 1] if k + 2 < len(p) else "unknown"), "source": f"{GB[0]}@{GB[1][:8]}"}

    zip_members("gb", GB[0], GB[1], "GenBuster-Bench.zip", pick, row)


def genvideo():
    from huggingface_hub import HfFileSystem

    src, have = "genvideo", done("genvideo")
    shard = f"dataset_shard_{GV_SHARD:06d}.tar"
    with HfFileSystem().open(f"datasets/{GV[0]}@{GV[1]}/{shard}", block_size=2 ** 22) as fh, tarfile.open(fileobj=fh, mode="r|") as tar:
        pending = {}
        for m in tar:  # streamed: members arrive in order, json and mp4 of a key side by side
            if not m.isfile():
                continue
            key, ext = m.name.rsplit(".", 1)
            pending.setdefault(key, {})[ext] = tar.extractfile(m).read()
            if {"json", "mp4"} <= pending[key].keys():
                d = pending.pop(key)
                info = json.loads(d["json"])
                vid = os.path.basename(info["filename"]).rsplit(".", 1)[0]  # as train_video.extract
                f = os.path.join(src, vid + ".mp4")
                if f not in have:
                    open(os.path.join(OUT, f), "wb").write(d["mp4"])
                    log(src, {"file": f, "vid": vid, "y": int(info["is_ai_generated"]), "gen": info["generator"],
                              "subset": "genvideo", "licence": "MIT", "source": f"{GV[0]}@{GV[1][:8]}/{shard}"})


def r2_meta():
    return {m["vid"]: m for m in json.load(open(os.path.join(ROOT, "new_video_meta.json")))}


def aigvd():
    names = [v.split("aigvd_real/", 1)[1].replace("__", "/") for v, m in r2_meta().items() if m["subset"] == "aigvd"]
    meta = r2_meta()

    def row(n):
        vid = "new:aigvd_real/" + n.replace("/", "__")
        return {"vid": vid, "y": 0, "gen": "real", "subset": "aigvd", "split": meta[vid]["split"], "licence": "CC BY 4.0",
                "source": f"{R3.AIGVD[0]}@{R3.AIGVD[1][:8]}/AIGVDBench/Real/Real.zip"}

    zip_members("aigvd", *R3.AIGVD, "AIGVDBench/Real/Real.zip", names, row)


def rapidata():
    from huggingface_hub import HfApi, hf_hub_url

    src, have, urls = "rapidata", done("rapidata"), {}
    for m in ("moonvalley-marey", "veo3.1"):
        repo = f"Rapidata/text-2-video-human-preferences-{m}"
        info = R3.retry(HfApi().dataset_info, repo)
        for s in info.siblings:
            if s.rfilename.endswith(".mp4"):
                urls.setdefault(os.path.basename(s.rfilename), (hf_hub_url(repo, s.rfilename, repo_type="dataset", revision=info.sha),
                                                                 f"{repo}@{info.sha[:8]}"))
    jobs = [(v, m) for v, m in r2_meta().items() if m["subset"] == "rapidata"]

    def one(j):
        vid, m = j
        name = os.path.basename(vid)
        f = os.path.join(src, name.rsplit(".", 1)[0] + ".mkv")
        if f in have:
            return
        R3.clip(urls[name][0], os.path.join(OUT, f))  # first 2 s (round 2 kept only 1 s)
        log(src, {"file": f, "vid": vid, "y": 1, "gen": m["gen"], "subset": "rapidata", "split": m["split"],
                  "licence": "Apache-2.0", "source": urls[name][1]})

    R3.run(jobs, one)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    src = sys.argv[1]
    os.makedirs(os.path.join(OUT, src), exist_ok=True)
    {"gb": gb, "genvideo": genvideo, "aigvd": aigvd, "rapidata": rapidata}[src]()
