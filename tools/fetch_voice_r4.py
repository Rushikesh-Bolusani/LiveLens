"""Download the round-4 voice data: TTS systems round 3 lacked + more varied real speech, pinned revisions, all to D:.
Authorised by Rushi in chat on 2026-12-25 ("The model needs video and audio training instead, because it is giving
wrong readings"; "dont ask me anything, just do it"); this does not touch DATASET_APPROVED.txt. Licences read on each
dataset page on 2026-12-25 (also in packaging/THIRD_PARTY.md). Resumes: files already on disk are skipped.

  AI
  gpt4o   LALM-emotional-damage/gpt-4o-mini-tts (MIT): OpenAI gpt-4o-mini-tts, emotional prompts. Whole set (316 MB).
  cosy    LALM-emotional-damage/cosyvoice-clone (MIT): CosyVoice voice clones. 1 of 6 shards.
  hailuo  unlimitedbytes/hailuo-ai-voices (MIT): Hailuo / MiniMax voices. 1 row group of 1 of 86 shards.
  kokoro  darknight054/med-mts-audio-kokoro-82m (Apache-2.0): Kokoro-82M. 1 row group of 1 of 7 test shards.
  el2     WpythonW/elevenlabs_multilingual_v2-technical-speech (Apache-2.0): ElevenLabs multilingual v2. TEST only.
  REAL
  lsother openslr/librispeech_asr test.other (CC BY 4.0): harder LibriSpeech speakers / recordings.
  ami     edinburghcstr/ami sdm test (CC BY 4.0): meeting speech, one distant microphone. 4 row groups (meetings).
  fleurs  google/fleurs en_us test (CC BY 4.0): read speech, many speakers and microphones. TEST only (unseen real
          source): the first ~40 MB of audio/test.tar.gz, read as a stream.
Skipped: XTTS sets on the Hub carry no licence; Fish Speech / ElevenLabs (Sh1man) / expressive-tts are NC; VCTK is
a loader script for an 11 GB zip; Common Voice on the Hub needs accepting terms; People's Speech is already in
Asphalon.

The connection was ~15-180 KB/s on 2026-12-25 (shared), so whole files were out of reach: parquet row groups are
read with short HTTP range requests (RangeFile), spread over each file (LibriSpeech and Hailuo files are ordered by
speaker / voice, so spread row groups = more voices), round-robin over the sources, one saved file per row group.
VoxPopuli (CC0) keeps 520-620 MB in one row group: not fetched. FLEURS' parquet has one 409 MB row group, so its
tar.gz is read from the start instead and stopped after FLEURS_MB.

  python -I tools/fetch_voice_r4.py [names...]
"""
import io
import os
import sys
import time

import numpy as np

OUT = r"D:\Downloads\LiveLens_app_v2\train_data\voice_r4\raw"
REPOS = {  # key: (repo, revision, files)
    "gpt4o": ("LALM-emotional-damage/gpt-4o-mini-tts", "9b3c54b9b5", ["data/train-00000-of-00001.parquet"]),
    "el2": ("WpythonW/elevenlabs_multilingual_v2-technical-speech", "808f6afdf6", ["data/test-00000-of-00001.parquet"]),
    "kokoro": ("darknight054/med-mts-audio-kokoro-82m", "8e751b50a4bd86a3e5c3c41a81fe592ed8fb14ad", ["data/test-00000-of-00007.parquet"]),
    "cosy": ("LALM-emotional-damage/cosyvoice-clone", "331a961e1b", ["data/train-00000-of-00006.parquet"]),
    "lsother": ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1", ["all/test.other/0000.parquet"]),
    "fleurs": ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd", ["data/en_us/audio/test.tar.gz"]),
    "ami": ("edinburghcstr/ami", "46f28f2503e2ec48f8867a84eef356c70476beab", ["sdm/test-00000-of-00004.parquet"]),
    "hailuo": ("unlimitedbytes/hailuo-ai-voices", "42040bfdbd099e091a6e859b72df295473a0a0e4",
               ["data/full-00000-of-00086.parquet"]),
}


def full_rev(repo, rev):
    from huggingface_hub import HfApi

    return rev if len(rev) == 40 else HfApi().dataset_info(repo, revision=rev).sha


RG = {"gpt4o": 5, "el2": 1, "cosy": 3, "kokoro": 1, "hailuo": 1, "lsother": 6, "ami": 4}  # row groups per file (~110 KB/s)
FLEURS_MB = 40


def fetch_fleurs():
    """The first FLEURS_MB of the gzipped tar, member by member, into raw/fleurs/*.wav (complete members only)."""
    import tarfile

    d = os.path.join(OUT, "fleurs")
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    f = _open("fleurs", REPOS["fleurs"][2][0])
    with tarfile.open(fileobj=f, mode="r|gz") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".wav"):
                open(os.path.join(d, os.path.basename(m.name)), "wb").write(t.extractfile(m).read())
            if f.tell() > FLEURS_MB << 20:
                break
    open(os.path.join(d, "done"), "w").close()
    print("fleurs", len(os.listdir(d)) - 1, "clips", flush=True)


class RangeFile(io.RawIOBase):
    """Read-only file over HTTP range requests of at most 1 MB, each retried: on the shared link long requests were
    cut off (handshake / read timeouts, 'peer closed connection'), short ones got through."""

    def __init__(self, repo, rev, f, piece=1 << 20):
        from huggingface_hub import get_session, hf_hub_url

        self.url, self.s, self.piece, self.pos = hf_hub_url(repo, f, repo_type="dataset", revision=rev), get_session(), piece, 0
        self.cdn = self.url  # the signed CDN address after the first redirect; back to the Hub address if it fails
        self.size = int(self._get(0, 0, head=True))

    def _get(self, a, b, head=False):
        for attempt in range(40):
            try:
                r = self.s.get(self.cdn, headers={"Range": f"bytes={a}-{b}"}, timeout=60, follow_redirects=True)
                r.raise_for_status()
                self.cdn = str(r.url)
                return r.headers["Content-Range"].split("/")[-1] if head else r.content
            except Exception as e:
                print("range retry", attempt, str(e)[:100], flush=True)
                self.cdn = self.url
                time.sleep(min(60, 5 * (attempt + 1)))
        raise IOError(f"range {a}-{b} failed")

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        out = b"".join(self._get(a, min(end, a + self.piece) - 1) for a in range(self.pos, end, self.piece))
        self.pos = end
        return out


def _open(key, f):
    repo, rev, _ = REPOS[key]
    return RangeFile(repo, full_rev(repo, rev), f)


def plan(key):
    """(file, row group) pairs to fetch for a source, spread evenly over each file."""
    import pyarrow.parquet as pq

    out = []
    for f in REPOS[key][2]:
        n = pq.ParquetFile(_open(key, f)).metadata.num_row_groups
        out += [(f, int(g)) for g in np.unique(np.linspace(0, n - 1, min(RG[key], n)).round())]
    return out


def fetch_rg(key, f, g):
    import pyarrow.parquet as pq

    files = REPOS[key][2]
    dst = os.path.join(OUT, key, f"{files.index(f)}_rg{g:03d}.parquet")
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    t = pq.ParquetFile(_open(key, f)).read_row_group(g)
    pq.write_table(t, dst + ".part")
    os.replace(dst + ".part", dst)
    print(key, dst, t.num_rows, flush=True)


def main(which):
    if "fleurs" in which:
        fetch_fleurs()
        which = [k for k in which if k != "fleurs"]
    plans = {}
    for key in which:
        for attempt in range(10):
            try:
                plans[key] = plan(key)
                break
            except Exception as e:
                print(key, "plan retry", attempt, str(e)[:120], flush=True)
                time.sleep(30)
    for rnd in range(max(len(p) for p in plans.values())):  # round-robin: every source gets some data early
        for key, p in plans.items():
            if rnd < len(p):
                for attempt in range(10):  # the shared connection drops: retry the row group
                    try:
                        fetch_rg(key, *p[rnd])
                        break
                    except Exception as e:
                        print(key, p[rnd], "retry", attempt, str(e)[:120], flush=True)
                        time.sleep(30)


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    main(sys.argv[1:] or list(RG) + ["fleurs"])
