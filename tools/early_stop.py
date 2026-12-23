"""Early stopping for video and audio checks: decide as soon as the running mean is clearly AI or clearly human.
Rule (livelens.settle): after at least kmin scores, stop when the mean is >= hi or <= lo; at kmax, decide anyway.
lo / hi / kmin are chosen on dev only (fewest scores needed, without more errors than watching/listening to it all);
test is scored once with the chosen rule.

Video: frame-head scores of the screen-look frames of each video, in time order (GenVideo: 4 frames spread over the
  video; GenBuster: 4 frames over the first ~2 s). Dev = the video-disjoint dev split; test = held-out GenVideo +
  GenBuster ood/wild fakes vs held-out real.
Audio: voice-head scores of 4 s windows of clips recorded through this laptop's speakers. Clips from the same source
  video and label are chained into one stream, as if listening on. Dev = loopback_test_clean_noenh (used to choose the
  voice model); test = loopback_test2_clean_noenh.

  python tools/early_stop.py      # prints and writes reports/early_stop.md
"""
import json
import os
import sys
from itertools import product

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from livelens import settle  # noqa: E402

ROOT = r"D:\Downloads\LiveLens_app_v2\train_data"
REPORT = os.path.join(os.path.dirname(__file__), "..", "reports", "early_stop.md")


def video_streams():
    import torch

    import frame_ssl as F
    from tools.train_video import FEAT, GB_FEAT, GB_META, META, predict
    from tools.train_voice import split_of

    X, meta = np.load(FEAT, mmap_mode="r"), json.load(open(META))
    for m in meta:
        m["subset"] = "genvideo"
    Xg, mg = np.load(GB_FEAT, mmap_mode="r"), json.load(open(GB_META))
    h = F.head().to("cuda" if torch.cuda.is_available() else "cpu")
    s = np.concatenate([predict(h, np.asarray(Z)) for Z in (X, Xg)])
    out = {}
    for m, p in zip(meta + mg, s):
        if m["view"] != "screen":
            continue
        sp = "ood" if m["subset"] in ("ood", "wild") else split_of("genvideo:" + m["vid"])
        out.setdefault(m["vid"], {"y": m["y"], "sp": sp, "real": m["gen"] == "real", "subset": m["subset"], "s": []})["s"].append(float(p))
    dev = [v for v in out.values() if v["sp"] == "dev"]
    test = [v for v in out.values() if v["sp"] == "test" and v["subset"] == "genvideo"]
    test_gb = [v for v in out.values() if (v["sp"] == "ood" and v["y"] == 1) or (v["subset"] != "genvideo" and v["real"] and v["sp"] == "test")]
    return dev, {"GenVideo held-out": test, "GenBuster modern generators vs held-out real": test_gb}


def audio_streams(name):
    import soundfile as sf
    import torch

    import voice_ssl as V

    d = os.path.join(ROOT, name)
    clips = json.load(open(os.path.join(d, "meta.json")))["clips"]
    h = V.head()
    streams = {}
    for c in clips:
        x, sr = sf.read(os.path.join(d, c["file"]), dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        from voice import to_mono16k

        w = V.windows(to_mono16k(x, sr))  # as score_voice does
        with torch.no_grad():
            p = torch.sigmoid(h(V.embed(w))).float().cpu().numpy().ravel().tolist()
        streams.setdefault((c["group"], c["y"]), {"y": c["y"], "s": []})["s"] += p
    return list(streams.values())


def run(streams, rule, kmax):
    """(error rate, mean scores used, share decided before kmax)."""
    err, used, early = 0, 0, 0
    for v in streams:
        s = v["s"][:kmax]
        for k in range(1, len(s) + 1):
            d = settle(s[:k], *rule, kmax=min(kmax, len(s)))
            if d is not None:
                err += (d >= 0.5) != v["y"]
                used += k
                early += k < len(s)
                break
    n = len(streams)
    return err / n, used / n, early / n


ALL = lambda kmax: (0.0, 1.0, kmax)  # never stops early: the mean of every score, today's behaviour


def choose(dev, kmax):
    full = run(dev, ALL(kmax), kmax)
    best = None
    for kmin, lo, hi in product((1, 2, 3), np.arange(0.05, 0.45, 0.05), np.arange(0.6, 0.97, 0.05)):
        rule = (round(float(lo), 2), round(float(hi), 2), kmin)
        r = run(dev, rule, kmax)
        if r[0] <= full[0] and (best is None or r[1] < best[1][1]):  # no more dev errors than using it all
            best = (rule, r)
    return full, best


def main():
    out = ["# Early stopping: decide before the end", "", __doc__.split("\n\n")[0].replace("\n", " "), "",
           "| Mode | Set | n streams | rule (lo, hi, kmin) | error, all scores | error, early stop | scores used (mean) | decided early |",
           "|---|---|---|---|---|---|---|---|"]
    rules = {}
    for mode, unit, kmax, (dev, tests) in (("video", "frames", 4, video_streams()),
                                            ("audio", "4 s windows", 5, (audio_streams("loopback_test_clean_noenh"),
                                                                         {"fresh speaker recordings (TEST 2)": audio_streams("loopback_test2_clean_noenh")}))):
        full, (rule, r) = choose(dev, kmax)
        rules[mode] = rule
        out.append(f"| {mode} | dev (chosen here) | {len(dev)} | {rule} | {full[0]:.1%} | {r[0]:.1%} | {r[1]:.2f} of {full[1]:.2f} {unit} | {r[2]:.0%} |")
        for name, st in tests.items():
            f, e = run(st, ALL(kmax), kmax), run(st, rule, kmax)
            out.append(f"| {mode} | **{name}** (test, once) | {len(st)} | {rule} | {f[0]:.1%} | {e[0]:.1%} | {e[1]:.2f} of {f[1]:.2f} {unit} | {e[2]:.0%} |")
    out += ["", "Chosen rules (copied into livelens.EARLY): " + json.dumps(rules)]
    open(REPORT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    main()
