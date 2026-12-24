"""Simulated speaker playback chain ('Audio enhancements'), for tools/train_voice_r3.py. numpy / scipy / soxr /
soundfile only, so the worker processes that run it stay small (no torch)."""
import io

import numpy as np
import soundfile as sf

DEV_FS = 48000  # the sound device rate; audio_capture.py records at 48 kHz and resamples with voice.to_mono16k


def _biquad(x, fs, kind, f0, gain_db, q=0.707):
    """RBJ cookbook shelf / peaking filter."""
    from scipy import signal

    A, w0 = 10 ** (gain_db / 40), 2 * np.pi * f0 / fs
    c, al = np.cos(w0), np.sin(w0) / (2 * q)
    if kind == "peak":
        b, a = [1 + al * A, -2 * c, 1 - al * A], [1 + al / A, -2 * c, 1 - al / A]
    else:
        s, sq = (1 if kind == "low" else -1), 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - s * (A - 1) * c + sq), s * 2 * A * ((A - 1) - s * (A + 1) * c), A * ((A + 1) - s * (A - 1) * c - sq)]
        a = [(A + 1) + s * (A - 1) * c + sq, -s * 2 * ((A - 1) + s * (A + 1) * c), (A + 1) + s * (A - 1) * c - sq]
    return signal.lfilter(b, a, x)


def _agc(x, fs, target_db, strength, attack, release, max_gain_db=18):
    """'Loudness equalisation': an envelope follower (10 ms frames) pulls the level towards target_db."""
    hop = fs // 100
    n = len(x) // hop + 1
    fr = np.pad(x, (0, n * hop - len(x)))[: n * hop].reshape(n, hop)
    lvl = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-10)
    env, e = np.empty(n), lvl[0]
    ka, kr = np.exp(-0.01 / attack), np.exp(-0.01 / release)
    for i, v in enumerate(lvl):
        k = ka if v > e else kr
        e = k * e + (1 - k) * v
        env[i] = e
    g = np.clip(strength * (target_db - env), -max_gain_db, max_gain_db)
    g[env < -60] = 0  # silence is not pumped up
    return x * np.interp(np.arange(len(x)), np.arange(n) * hop + hop // 2, 10 ** (g / 20))


def _reverb(x, fs, rt60, wet, rng):
    from scipy import signal

    n = int(rt60 * fs)
    ir = rng.normal(size=n) * np.exp(-6.9 * np.arange(n) / n)
    ir[: int(0.002 * fs)] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
    return (1 - wet) * x + wet * signal.oaconvolve(x, ir)[: len(x)]


def _surround(x, fs, delay, mix):
    """Virtual surround on a mono fold-down: delayed, high-passed copies comb-filter the sound."""
    d = int(delay * fs)
    return x + mix * np.concatenate([np.zeros(d), x[:-d]]) - 0.5 * mix * np.concatenate([np.zeros(2 * d), x[:-2 * d]])


def _codec(x, fs, kind, rng):
    """Lossy re-encode (a stream or call before playback), in memory with libsndfile."""
    import soxr

    b = io.BytesIO()
    if kind == "opus":
        y = soxr.resample(x, fs, 48000).astype(np.float32)
        sf.write(b, np.clip(y, -1, 1), 48000, format="OGG", subtype="OPUS")
        r = 48000
    elif kind == "mp3":
        sf.write(b, np.clip(x, -1, 1).astype(np.float32), fs, format="MP3", subtype="MPEG_LAYER_III",
                 compression_level=float(rng.uniform(0.3, 0.9)))
        r = fs
    else:
        sf.write(b, np.clip(x, -1, 1).astype(np.float32), fs, format="OGG", subtype="VORBIS",
                 compression_level=float(rng.uniform(0.3, 0.9)))
        r = fs
    b.seek(0)
    y, sr = sf.read(b, dtype="float32")
    y = soxr.resample(y, sr, fs) if sr != fs else y
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def enhance(x, rng, fs=DEV_FS, preset=None):
    """One random speaker 'enhancement' chain at the device rate (x at fs). preset: a fixed dict of the same knobs, for
    the offline 'enhancements on' versions of the real loopback recordings."""
    p = preset or {
        "codec": rng.choice(["none", "none", "mp3", "opus", "vorbis"]),
        "bass": rng.uniform(3, 12) if rng.random() < 0.6 else 0, "bass_f": rng.uniform(80, 250),
        "presence": rng.uniform(-4, 9) if rng.random() < 0.5 else 0, "presence_f": rng.uniform(1500, 5000),
        "treble": rng.uniform(-8, 8) if rng.random() < 0.4 else 0, "treble_f": rng.uniform(4000, 10000),
        "surround": (rng.uniform(0.003, 0.02), rng.uniform(0.2, 0.7)) if rng.random() < 0.35 else None,
        "reverb": (rng.uniform(0.08, 0.6), rng.uniform(0.1, 0.45)) if rng.random() < 0.45 else None,
        "agc": (rng.uniform(-26, -14), rng.uniform(0.4, 1.0), rng.uniform(0.005, 0.05), rng.uniform(0.1, 1.0))
        if rng.random() < 0.6 else None,
        "limit": rng.uniform(1, 5) if rng.random() < 0.5 else 0, "clip": rng.uniform(0.3, 0.8) if rng.random() < 0.1 else 0,
        "noise_db": rng.uniform(25, 55),
    }
    x = np.asarray(x, np.float64)
    x = 0.3 * x / (np.abs(x).max() + 1e-9)
    if p["codec"] != "none":
        x = _codec(x, fs, p["codec"], rng)
    if p["bass"]:
        x = _biquad(x, fs, "low", p["bass_f"], p["bass"])
    if p["presence"]:
        x = _biquad(x, fs, "peak", p["presence_f"], p["presence"], 1.0)
    if p["treble"]:
        x = _biquad(x, fs, "high", p["treble_f"], p["treble"])
    if p["surround"]:
        x = _surround(x, fs, *p["surround"])
    if p["reverb"]:
        x = _reverb(x, fs, *p["reverb"], rng)
    if p["agc"]:
        x = _agc(x, fs, *p["agc"])
    x = 0.5 * x / (np.abs(x).max() + 1e-9)
    if p["limit"]:  # soft limiter driven into saturation
        x = np.tanh(p["limit"] * x) / np.tanh(p["limit"] * 0.5) * 0.5
    if p["clip"]:
        x = np.clip(x, -p["clip"] * 0.5, p["clip"] * 0.5)
    x = x + rng.normal(0, 1, len(x)) * np.sqrt(np.mean(x ** 2)) * 10 ** (-p["noise_db"] / 20)
    return x.astype(np.float32)


# two fixed 'enhancements on' presets for the loopback TEST recordings (offline; nothing is played or recorded)
PRESETS = {
    "enh A: bass boost + loudness EQ + virtual surround": dict(
        codec="none", bass=9, bass_f=150, presence=0, presence_f=3000, treble=3, treble_f=8000, surround=(0.012, 0.45),
        reverb=(0.25, 0.25), agc=(-20, 0.8, 0.01, 0.5), limit=2.5, clip=0, noise_db=45),
    "enh B: loudness EQ + presence + limiter + Opus": dict(
        codec="opus", bass=4, bass_f=100, presence=6, presence_f=3500, treble=-3, treble_f=7000, surround=None,
        reverb=None, agc=(-16, 1.0, 0.005, 0.2), limit=4, clip=0, noise_db=40),
}


def _job(a):
    w, seed = a
    return chain16(w, np.random.default_rng(seed))


def chain16(w, rng):
    """enhance() for a 16 kHz training window: up to the device rate, the chain, then back as the app resamples."""
    import soxr

    y = soxr.resample(enhance(soxr.resample(w, 16000, DEV_FS), rng), DEV_FS, 16000, quality="soxr_hq")  # = voice.to_mono16k
    return np.pad(y, (0, max(0, len(w) - len(y))))[: len(w)].astype(np.float32)
