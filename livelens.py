"""LiveLens engine: no window code, so it can be tested without a screen."""
import time
from collections import deque

from scoring import verdict

MODES = {"image": True, "text": True, "voice": True, "video": True}  # False = not built yet
SMOOTH = 3  # shortcut: mean of the last 3 scores hides single-frame flicker; tune after evaluation


def ocr(img):
    import os
    import shutil

    import pytesseract  # needs the Tesseract program installed; imported late so image mode works without it

    win_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # the Windows installer does not add itself to PATH
    if not shutil.which("tesseract") and os.path.exists(win_default):
        pytesseract.pytesseract.tesseract_cmd = win_default
    return pytesseract.image_to_string(img)


class Monitor:
    def __init__(self, mode, region, grab, scorers):
        if not MODES.get(mode):
            raise ValueError(f"{mode} mode is not built yet")
        self.mode, self.region, self.grab, self.scorers = mode, region, grab, scorers
        self.timeline, self.recent = [], deque(maxlen=SMOOTH)
        self.t0 = time.time()

    def step(self):
        """One capture and score. Returns (smoothed probability or None, verdict text)."""
        img = self.grab(self.region)
        p = self.scorers[self.mode](img)
        if p is None:  # text too short to judge
            return None, "Nothing to judge (too short, silent or no audio)"
        self.recent.append(p)
        s = sum(self.recent) / len(self.recent)
        self.timeline.append((round(time.time() - self.t0, 1), s))
        return s, verdict(s)

    def summary(self):
        if not self.timeline:
            return "No scores yet."
        ps = [p for _, p in self.timeline]
        flagged = [t for t, p in self.timeline if verdict(p) == "Likely AI"]
        out = f"{len(ps)} checks, average AI score {sum(ps) / len(ps):.0%}, {len(flagged)} flagged as likely AI"
        return out + (f" (first at {flagged[0]}s)" if flagged else "")


def default_scorers():
    from fusion import fuse
    from scoring import score_image, score_text
    from voice import score_voice

    def voice(clip):  # clip = (samples, sample_rate) or (None, sr) when no audio device
        return None if clip[0] is None else score_voice(*clip)

    def video(bundle):  # bundle = {"frame": image, "audio": (samples, sr)}
        return fuse(score_image(bundle["frame"]), voice(bundle["audio"]))[0]

    return {"image": score_image, "text": lambda img: score_text(ocr(img)), "voice": voice, "video": video}


def default_grab(mode, seconds=4.0):
    """Capture function for a mode. Voice records audio; video grabs a frame and records audio for the same window."""
    from audio_capture import record
    from capture import grab

    if mode == "voice":
        return lambda region: record(seconds)
    if mode == "video":
        return lambda region: {"frame": grab(region), "audio": record(seconds)}
    return grab
