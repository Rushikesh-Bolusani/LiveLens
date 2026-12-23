"""Real playback-chain sets: play clips through this laptop's speakers and record them back with loopback, exactly
the path the app uses (real time).
  python tools/record_loopback.py            # 300 held-out TEST clips -> loopback_test (reported, never trained on)
  python tools/record_loopback.py train 1600 # TRAIN-split clips, cropped to 4 s -> loopback_train (trained on)
  python tools/record_loopback.py test2      # 300 OTHER test-split clips -> loopback_test2 (fresh confirmation set)"""
import json
import os
import sys
import threading
import time
import winsound

import numpy as np
import soundcard as sc
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.train_voice import ROOT, gary_rows, itw_rows, split_of  # noqa: E402
from voice import to_mono16k  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
OUT = os.path.join(ROOT, "loopback_" + os.environ.get("LOOPBACK_NAME", SPLIT))  # same clips, another chain setting
PER_CLASS = int(sys.argv[2]) // 2 if len(sys.argv) > 2 else 150
DATA_SPLIT = "test" if SPLIT == "test2" else SPLIT
USED = {c["id"] for c in json.load(open(os.path.join(ROOT, "loopback_test_clean_noenh", "meta.json")))["clips"]} if SPLIT == "test2" else set()
CROP = 4.2 if SPLIT == "train" else None  # train clips: first 4.2 s is all the head sees


def pick():
    """Balanced clips of the chosen split from both datasets (deterministic). Pass 1 picks ids, pass 2 decodes them,
    so the train split never sits in memory."""
    rng = np.random.default_rng({"test": 3, "test2": 29}.get(SPLIT, 11))
    chosen = []
    for src, n in ((gary_rows, PER_CLASS // 2), (itw_rows, PER_CLASS // 2)):
        pool = {0: [], 1: []}
        for m, x, sr in src():
            if split_of(m["ds"] + ":" + m["group"]) == DATA_SPLIT and m["id"] not in USED and 3 <= len(x) / sr <= 10:
                pool[m["y"]].append(m["id"])
        ids = {pool[y][i] for y in (0, 1) for i in rng.choice(len(pool[y]), size=min(n, len(pool[y])), replace=False)}
        chosen += [(m, to_mono16k(x, sr)) for m, x, sr in src() if m["id"] in ids]
    return chosen


def lead_silent(rec_x, sr=48000):
    return float(np.sqrt((rec_x[: sr // 10] ** 2).mean())) < 1e-4


def main():
    os.makedirs(OUT, exist_ok=True)
    spk = sc.get_microphone(sc.default_speaker().name, include_loopback=True)
    meta, tmp = [], os.path.join(OUT, "_play.wav")
    for k, (m, x) in enumerate(pick()):
        x = x[: int(CROP * 16000)] if CROP else x
        sf.write(tmp, x, 16000)
        dur = len(x) / 16000
        player = threading.Thread(target=lambda: (time.sleep(0.15), winsound.PlaySound(tmp, winsound.SND_FILENAME)))
        for _ in range(20):  # the 0.1 s before playback must be silent: any other sound (a browser tab...) spoils the clip
            with spk.recorder(samplerate=48000, channels=2) as rec:
                player.start()
                rec_x = rec.record(numframes=int((dur + 0.4) * 48000))
            player.join()
            if lead_silent(rec_x):
                break
            print("other sound is playing; waiting", flush=True)
            time.sleep(15)
            player = threading.Thread(target=lambda: (time.sleep(0.15), winsound.PlaySound(tmp, winsound.SND_FILENAME)))
        else:
            raise SystemExit("other audio kept playing through the speakers; stop it and run again")
        name = f"{k:03d}_{m['ds']}_{m['id']}.wav"
        sf.write(os.path.join(OUT, name), rec_x.mean(1).astype(np.float32), 48000)
        meta.append({**m, "file": name})
        if k % 25 == 0:  # save progress, so an interrupted run is still usable
            print(k, m["ds"], m["y"], flush=True)
            json.dump({"speaker": sc.default_speaker().name, "clips": meta}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    os.remove(tmp)
    json.dump({"speaker": sc.default_speaker().name, "clips": meta}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print("recorded", len(meta), "via", sc.default_speaker().name)


if __name__ == "__main__":
    main()
