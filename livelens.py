"""LiveLens engine: no window code, so it can be tested without a screen."""
import time
from collections import deque

from scoring import MIN_WORDS, verdict

MODES = {"image": True, "text": True, "voice": True, "video": True}  # False = not built yet
SMOOTH = 3  # shortcut: mean of the last 3 scores hides single-frame flicker; tune after evaluation
NOTHING = {"text": f"Too short to judge (under {MIN_WORDS} words read)", "voice": "No audio detected (silent, or no audio device)",
           "image": "Nothing to judge", "video": "Nothing to judge (no frame and no audio)"}
# Modes whose model has not passed evaluation on real-world data never get a Likely AI / Likely human verdict.
# Voice v1 (AASIST, ASVspoof 2019 studio audio) scored a real TED talk 0.92-1.00 "AI" and swung with volume, so it is
# only a fallback. Voice v2 (voice_ssl.py, reports/voice_training.md), trained with clean recordings made through this
# laptop's speakers (Audio Enhancements off), round 3 also on ASVspoof 5, ElevenLabs v4 and simulated enhancements: on
# fresh held-out clips played the same way, AUC 0.991, 2% of real voices called AI, 17% of AI voices missed (with
# enhancements simulated on them: 1-4% / 13-16%). It gives verdicts when its head is present.
def _voice_v2():
    import os

    from voice_ssl import HEAD

    return os.path.exists(HEAD)


UNVALIDATED = {} if _voice_v2() else {
    "voice": "No verdict: the voice model is not yet validated on real-world audio (it rated a real TED talk as AI)"}
BLACK = "Region is black: protected (DRM) video cannot be analysed. No result."


def settle(scores, lo, hi, kmin, kmax):
    """Early stop: the running mean once it is clearly AI (>= hi) or clearly human (<= lo) after kmin scores, or at kmax
    scores whatever it is; None = keep watching / listening. lo, hi, kmin chosen on dev data (tools/early_stop.py)."""
    k = len(scores)
    m = sum(scores) / k if k else None
    if k >= min(kmin, kmax) and (m >= hi or m <= lo) or k >= kmax:
        return m
    return None


EARLY = {"video": (0.35, 0.7, 3), "voice": (0.15, 0.6, 1)}  # (lo, hi, kmin) chosen on dev: reports/early_stop.md
CAP = {"video": 8, "voice": 5}  # at most 8 frames (one a second) / five 4 s windows, then decide anyway
WINDOW = 4.0  # seconds of sound per voice score (the voice model's window)


def decide_early(mode, frame, sound, scorers, progress=lambda text: None, every=1.0):
    """One Video or Audio check that stops as soon as the answer is clear instead of a fixed length.
    Video: a frame a second (frame() -> image) while sound(4.0) records; stops once the frames settle and, if speech
    was heard, its first 4 s window is in. Audio: stops after the first clearly judged 4 s window.
    Returns (p or None, verdict note, seconds used, last audio clip)."""
    import threading

    from fusion import fuse

    t0, done, heard, clips = time.time(), threading.Event(), [], []

    def listen():  # 4 s windows back to back, each scored as soon as it is in
        while not done.is_set() and len(clips) < CAP["voice"]:
            c = sound(WINDOW)
            clips.append(c)
            p = scorers["voice"](c)
            if p is not None:
                heard.append(p)
                if mode == "voice" and settle(heard, *EARLY["voice"], kmax=CAP["voice"]) is not None:
                    done.set()  # clear already: stop listening

    secs = lambda: round(time.time() - t0)
    if mode == "voice":
        listen_ = threading.Thread(target=listen, daemon=True)
        listen_.start()
        while listen_.is_alive():
            listen_.join(every)
            progress(f"Listening… {secs()} s")
        last = clips[-1] if clips else None
        if not heard:
            return None, NOTHING["voice"], secs(), last
        return settle(heard, 0.0, 1.0, 1, len(heard)), f"decided after {secs()} s of sound", secs(), last

    th = threading.Thread(target=listen, daemon=True)
    th.start()
    frames = []
    while len(frames) < CAP["video"]:
        t1 = time.time()
        img = frame()
        if not is_black(img):
            frames.append(scorers["frame"](img))
        progress(f"Watching and listening… {secs()} s")
        f = settle(frames, *EARLY["video"], kmax=CAP["video"]) if frames else None
        sound_in = len(clips) > 0 or not th.is_alive()  # the first 4 s window tells whether there is speech
        if f is not None and sound_in and (not heard or settle(heard, *EARLY["voice"], kmax=CAP["voice"]) is not None
                                           or len(frames) >= CAP["video"]):
            break
        time.sleep(max(0.0, every - (time.time() - t1)))
    done.set()
    last = clips[-1] if clips else None
    if not frames:
        return None, BLACK if not heard else NOTHING["video"], secs(), last
    fm = sum(frames) / len(frames)
    p, note = fuse(fm, sum(heard) / len(heard) if heard else None)
    return p, f"{note}, decided after {secs()} s", secs(), last


def is_black(img):
    """Protected video often captures as pure black; never score that."""
    import numpy as np
    from PIL import Image

    return isinstance(img, Image.Image) and int(np.asarray(img).max()) < 8


def ocr(img):
    import os
    import shutil
    import sys

    import pytesseract  # needs the Tesseract program installed; imported late so image mode works without it

    bundled = os.path.join(os.path.dirname(sys.executable), "tesseract", "tesseract.exe")  # copy shipped by the installer
    win_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # the Windows installer does not add itself to PATH
    if getattr(sys, "frozen", False) and os.path.exists(bundled):
        pytesseract.pytesseract.tesseract_cmd = bundled
    elif not shutil.which("tesseract") and os.path.exists(win_default):
        pytesseract.pytesseract.tesseract_cmd = win_default
    return pytesseract.image_to_string(img)


class Monitor:
    def __init__(self, mode, region, grab, scorers):
        if not MODES.get(mode):
            raise ValueError(f"{mode} mode is not built yet")
        self.mode, self.region, self.grab, self.scorers = mode, region, grab, scorers
        self.timeline, self.recent = [], deque(maxlen=SMOOTH)
        self.last_audio = None  # (samples, sr) of the latest capture, for the spectrogram; never saved to disk
        self.t0 = time.time()

    def step(self):
        """One capture and score. Returns (smoothed probability or None, verdict text).
        A scorer may return p or (p, note); the note (e.g. "video only (no audio)") is shown with the verdict."""
        cap = self.grab(self.region)
        audio = cap.get("audio") if isinstance(cap, dict) else cap if self.mode == "voice" else None
        if audio is not None and audio[0] is not None:
            self.last_audio = audio
        if is_black(cap["frame"] if isinstance(cap, dict) else cap):
            return None, BLACK
        out = self.scorers[self.mode](cap)
        p, note = out if isinstance(out, tuple) else (out, "")
        if p is None:
            return None, NOTHING[self.mode]
        self.recent.append(p)
        s = sum(self.recent) / len(self.recent)
        self.timeline.append((round(time.time() - self.t0, 1), s))
        return s, self.verdict(s) + (f", {note}" if note else "")

    def verdict(self, p):
        return f"Uncertain, {UNVALIDATED[self.mode][0].lower()}{UNVALIDATED[self.mode][1:]}" if self.mode in UNVALIDATED else verdict(p)

    def summary(self):
        if not self.timeline:
            return "No scores yet."
        ps = [p for _, p in self.timeline]
        flagged = [t for t, p in self.timeline if self.verdict(p) == "Likely AI"]
        out = f"{len(ps)} checks, average AI score {sum(ps) / len(ps):.0%}, {len(flagged)} flagged as likely AI"
        return out + (f" (first at {flagged[0]}s)" if flagged else "")


def spectrogram(x, sr, size=(280, 60), n_fft=512, hop=256):
    """Log-magnitude spectrogram (0-8 kHz) as a greyscale PIL image: dark = quiet, bright = loud."""
    import numpy as np
    from PIL import Image

    x = np.asarray(x, np.float32)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    mag = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)).T + 1e-6)
    mag = mag[: int(len(mag) * min(1.0, 8000 / (sr / 2)))]  # keep 0-8 kHz
    mag = np.clip((mag - (mag.max() - 70)) / 70, 0, 1)[::-1]  # 70 dB range, low frequencies at the bottom
    return Image.fromarray((mag * 255).astype(np.uint8)).resize(size, Image.BILINEAR)


def default_scorers():
    from fusion import fuse
    from scoring import score_image, score_text

    if _voice_v2():
        from voice_ssl import score_voice
    else:
        from voice import score_voice
    import frame_ssl

    score_frame = frame_ssl.score_frame if frame_ssl.available() else score_image  # video frames: trained head if present
    import text_ssl

    if text_ssl.available():  # text v2 (reports/text_training.md); v1 is the fallback
        score_text = text_ssl.score_text

    def voice(clip):  # clip = (samples, sample_rate) or (None, sr) when no audio device
        return None if clip[0] is None else score_voice(*clip)

    def video(bundle):  # bundle = {"frame": image, "audio": (samples, sr)}
        frame, audio = score_frame(bundle["frame"]), voice(bundle["audio"])
        if "voice" in UNVALIDATED:  # an unvalidated voice score must not sway the verdict; show it, don't count it
            return video_frame_only(frame, audio)
        return fuse(frame, audio)  # (score, note) so the UI says "video only"

    import image_ssl

    image = image_ssl.score_image if image_ssl.available() else score_image  # image v2 (reports/image_training.md)
    return {"image": image, "text": lambda img: score_text(ocr(img)), "voice": voice, "video": video, "frame": score_frame}


def video_frame_only(frame, audio):
    if frame is None:
        return None, ""
    if audio is None:
        return frame, "frame only (no audio)"
    return frame, f"judged on the frame; the voice model said {audio:.0%} but is not counted (not validated on real-world audio)"


def warm_up(mode):
    """Load the models a mode needs (and check the OCR program) before the first check, so errors show up at ON."""
    from scoring import detector

    import frame_ssl

    import image_ssl

    if mode == "image" and image_ssl.available():
        image_ssl.head(), frame_ssl.encoder()
    elif mode == "image" or (mode == "video" and not frame_ssl.available()):
        detector("image")
    if mode == "video" and frame_ssl.available():
        frame_ssl.head(), frame_ssl.encoder()
    if mode == "text":
        from PIL import Image

        ocr(Image.new("RGB", (40, 20), "white"))  # raises with a clear message if Tesseract is missing
        import text_ssl

        if text_ssl.available():
            text_ssl.encoder(text_ssl.head()[1])
        else:
            detector("text")
    if mode in ("voice", "video"):
        if _voice_v2():
            import voice_ssl

            voice_ssl.head(), voice_ssl.encoder()
        else:
            from voice import load

            load()


def default_grab(mode, seconds=4.0):
    """Capture function for a mode. Voice records audio; video grabs a frame and records audio for the same window."""
    from audio_capture import record
    from capture import grab

    if mode == "voice":
        return lambda region: record(seconds)
    if mode == "video":
        return lambda region: {"frame": grab(region), "audio": record(seconds)}
    return grab
