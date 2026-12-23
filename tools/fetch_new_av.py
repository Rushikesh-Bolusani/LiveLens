"""Download the second round of voice / video data (none of it was used before). Pinned revisions, all to D:.
Authorised by Rushi in chat on 2026-12-23 ("train the audio and video and also test it on the available videos, audios
on internet"); this does not touch DATASET_APPROVED.txt.

Audio
  asphalon = Ochakov64/asphalon-deepfake-audio @ f7fdf8c4 (real: LibriSpeech CC BY 4.0, Common Voice CC0, CREMA-D ODbL,
             People's Speech CC BY-SA; fake: Sesame CSM clones + voice clones, CC BY-SA 4.0). Shards 0-2.
  hailuo   = unlimitedbytes/hailuo-ai-voices @ 42040bfd (MIT): MiniMax Hailuo TTS voices. Shard 0. TEST only.
Video
  rapidata = Rapidata/text-2-video-human-preferences-<moonvalley-marey|veo3.1> (Apache-2.0): videos of 13 recent
             text-to-video models (Runway Gen-3 Alpha, Hunyuan, Pika 1/2.2, Luma Ray2, Sora, Veo 2/3/3.1, Wan 2.1,
             Mochi 1, Seedance 1 Pro, Marey, Kling 2.1), the model named in each file name; up to PER_MODEL per model,
             only the first CLIP_S seconds of each (streamed with ffmpeg).
  aigvd    = AIGVDBench/AIGVDBench @ bf48acaa (CC BY 4.0) Real.zip: N_REAL real videos read out of the 94 GB zip with
             HTTP range requests (the whole zip is never downloaded).

  python tools/fetch_new_av.py audio | rapidata | real
"""
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data"
ASPH = ("Ochakov64/asphalon-deepfake-audio", "f7fdf8c472bdd864bbc9dfa06a12832dffda4e65")
HAIL = ("unlimitedbytes/hailuo-ai-voices", "42040bfdbd099e091a6e859b72df295473a0a0e4")
AIGVD = ("AIGVDBench/AIGVDBench", "bf48acaa4920990af3dd2a511ea88e63354df305")
RAPIDATA = ["moonvalley-marey", "veo3.1"]
PER_MODEL, N_REAL = 25, 200  # sized for a ~150 KB/s line
CLIP_S, WORKERS = 1.0, 6  # 1 s: frames 0 and 15 even at 16 fps


def audio():
    from huggingface_hub import hf_hub_download

    for (repo, rev), files in ((ASPH, [f"data/train-{i:05d}-of-00112.parquet" for i in range(3)]),
                               (HAIL, ["data/full-00000-of-00086.parquet"])):
        for f in files:
            print(hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=os.path.join(ROOT, repo.split("/")[1])), flush=True)


def model_of(name):
    """Generator and prompt index from a Rapidata file name:
    '0002_alpha_3590243511.mp4' -> ('alpha', '2'); 'kling-v2.1-master-25-7-25_0003_77.mp4' -> ('kling-v2.1-master', '3');
    'veo31_02_0.mp4' -> ('veo31', '2')."""
    parts = name.rsplit(".", 1)[0].split("_")
    model, idx = (parts[1], parts[0]) if parts[0].isdigit() else ("_".join(parts[:-2]), parts[-2])
    return re.sub(r"-\d+-\d+-\d+$", "", model), str(int(idx))


assert model_of("0002_alpha_3590243511.mp4") == ("alpha", "2")
assert model_of("kling-v2.1-master-25-7-25_0003_77.mp4") == ("kling-v2.1-master", "3")
assert model_of("pika2.2_0010_5.mp4") == ("pika2.2", "10") and model_of("veo31_02_0.mp4") == ("veo31", "2")


def retry(f, *a, tries=20):
    for t in range(tries):
        try:
            return f(*a)
        except Exception as e:
            print("retry", t, type(e).__name__, str(e)[:120], flush=True)
            time.sleep(min(60, 5 * (t + 1)))
    raise RuntimeError("gave up")


def clip(url, dst):
    """Stream only the first CLIP_S seconds with ffmpeg (HTTP range requests): training uses frames 0 and 15 only."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    tmp = dst + ".part.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-rw_timeout", "60000000", "-i", url, "-t", str(CLIP_S),
                    "-an", "-c:v", "copy", "-y", tmp], check=True, timeout=900)
    os.replace(tmp, dst)


def rapidata():
    """moonvalley-marey holds the shared pool of all its models' videos in one folder (the other repos repeat parts of
    it, or hold only GIF links, e.g. Sora 2); veo3.1 adds Veo 3.1. Clips go to rapidata/pool/<file>."""
    from huggingface_hub import HfApi, hf_hub_url

    api, rng, got, revs, jobs = HfApi(), random.Random(23), {}, {}, []
    out = os.path.join(ROOT, "rapidata", "pool")
    os.makedirs(out, exist_ok=True)
    for m in RAPIDATA:
        repo = f"Rapidata/text-2-video-human-preferences-{m}"
        info = retry(api.dataset_info, repo)
        revs[repo] = info.sha
        by = {}
        for v in sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".mp4")):
            by.setdefault(model_of(os.path.basename(v))[0], []).append(v)
        for model, vs in sorted(by.items()):
            for v in rng.sample(vs, min(PER_MODEL, len(vs))):
                jobs.append((hf_hub_url(repo, v, repo_type="dataset", revision=info.sha), os.path.join(out, os.path.basename(v))))
            got[model] = min(PER_MODEL, len(vs))
        print(repo, got, flush=True)
    json.dump({"revisions": revs, "per_model": got, "clip_seconds": CLIP_S},
              open(os.path.join(ROOT, "rapidata", "fetched.json"), "w"), indent=1)
    rng.shuffle(jobs)  # every model gets some clips even if the run is cut short

    def safe(j):
        try:
            retry(clip, *j, tries=5)
        except Exception as e:
            print("skip", j[1], e, flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(safe, jobs)):
            print("clip", i + 1, len(jobs), flush=True)


def real():
    from huggingface_hub import HfFileSystem

    out = os.path.join(ROOT, "aigvd_real")
    os.makedirs(out, exist_ok=True)
    path = f"datasets/{AIGVD[0]}@{AIGVD[1]}/AIGVDBench/Real/Real.zip"
    index = os.path.join(out, "index.json")
    if not os.path.exists(index):  # the central directory of the 94 GB zip, read once (takes minutes on a slow line)
        z = zipfile.ZipFile(retry(lambda: HfFileSystem().open(path, block_size=2 ** 18)))
        json.dump([n for n in z.namelist() if n.lower().endswith((".mp4", ".webm", ".mov", ".avi", ".mkv"))], open(index, "w"))
    names = json.load(open(index))
    pick = random.Random(29).sample(names, min(N_REAL, len(names)))  # uniform: no bias towards small files
    local = threading.local()

    def one(n):
        dst = os.path.join(out, n.replace("/", "__"))
        if os.path.exists(dst):
            return
        if not hasattr(local, "z"):
            local.z = zipfile.ZipFile(HfFileSystem(skip_instance_cache=True).open(path, block_size=2 ** 20))
        with local.z.open(n) as src:
            data = src.read()
        with open(dst + ".part", "wb") as d:
            d.write(data)
        os.replace(dst + ".part", dst)

    def safe(n):
        try:
            retry(one, n, tries=5)
        except Exception:
            local.__dict__.pop("z", None)

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, _ in enumerate(ex.map(safe, pick)):
            print("real", i + 1, len(pick), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    {"audio": audio, "rapidata": rapidata, "real": real}[sys.argv[1]]()
