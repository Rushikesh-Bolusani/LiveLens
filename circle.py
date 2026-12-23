"""Circle to check: pure helpers behind the overlay (ui/overlay.html). Selection boxes, auto mode, verdict parsing,
the global hotkey. Window code lives in app.py and ui/; scoring goes through livelens.Monitor."""
import queue
import threading

from scoring import MIN_WORDS

LIMITS = ("Scores are estimates, not proof: never use them to accuse anyone.\n"
          "Text: words read off the screen (OCR), then a text detector. Image: an image detector. "
          "Audio: a speech detector trained on real public speeches and modern voice generators, with volume levelled. "
          "Video: frames scored by a detector trained on AI video generators, plus the audio.\n"
          "Easily fooled by music or noise, heavy compression, newer generators, screenshots of screenshots, "
          "short text and non-English text.\n"
          "Only the circled area and the playing audio are read, on this PC; nothing is uploaded or saved. "
          "Protected video may show black and can't be checked.")
MODES = ["auto", "text", "image", "video", "voice"]  # chip order in the sheet; "voice" is labelled Audio


def stroke_box(points, pad=12, size=None):
    """Bounding box (left, top, right, bottom) of a free-hand stroke, padded and clamped to the screen.
    None for a tap or a tiny scribble (nothing meaningful was circled)."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    l, t, r, b = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    if size:
        l, t, r, b = max(l, 0), max(t, 0), min(r, size[0]), min(b, size[1])
    return None if r - l < 2 * pad + 16 or b - t < 2 * pad + 16 else (int(l), int(t), int(r), int(b))


def tap_box(x, y, size, half=160):
    """A tap selects a square around the tapped point, kept fully on screen."""
    w, h = size
    half = min(half, w // 2, h // 2)
    l, t = min(max(x - half, 0), w - 2 * half), min(max(y - half, 0), h - 2 * half)
    return (int(l), int(t), int(l + 2 * half), int(t + 2 * half))


def select_box(points, size, tap_px=12):
    """Box for a pointer gesture in screen pixels: a tap (barely moved) or a circle/scribble."""
    moved = max(abs(x - points[0][0]) + abs(y - points[0][1]) for x, y in points)
    return tap_box(*points[0], size) if moved < tap_px else stroke_box(points, size=size)


def adjust_box(box, size, min_px=24):
    """A box the user resized by dragging its edges (screen pixels): ordered, inside the screen, at least min_px."""
    l, r = sorted((max(0, min(size[0], round(box[0]))), max(0, min(size[0], round(box[2])))))
    t, b = sorted((max(0, min(size[1], round(box[1]))), max(0, min(size[1], round(box[3])))))
    return None if r - l < min_px or b - t < min_px else (l, t, r, b)


def live_verb(mode):
    """The right verb per medium: images and text are watched, audio is listened to, video is both."""
    return {"voice": "Listening", "video": "Watching & listening"}.get(mode, "Watching")


def live_button(mode):
    return {"voice": "Listen live", "video": "Watch & listen live"}.get(mode, "Watch live")


def moving(a, b, level=12, share=0.02):
    """True when two grabs of the same region differ: a playing video or animation, not a blinking caret."""
    import numpy as np

    d = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16)).max(-1)
    return float(np.mean(d > level)) > share


def flat_share(img):
    """Share of pixels in the most common colour: high for text on a page, low for photos and art."""
    import numpy as np

    q = np.asarray(img.convert("RGB").resize((160, 160)))[..., :3] // 16
    _, n = np.unique(q.reshape(-1, 3), axis=0, return_counts=True)
    return float(n.max() / n.sum())


def auto_mode(text, img=None, motion=False):
    """Auto chip: moving pixels are video; enough words, or a few words on a flat page, are text; else an image.
    Short text goes to the text check (which says it is too short) instead of being scored as a picture."""
    words = len(text.split())
    if motion:
        return "video"
    if words >= MIN_WORDS or (words >= 5 and img is not None and flat_share(img) >= 0.6):
        return "text"
    return "image"


def parse_result(p, text, used=None):
    """Monitor.step() output -> what the UI shows. text is 'Likely AI, <note>' or a reason when p is None."""
    if p is None:
        return {"p": None, "verdict": None, "title": "Can't judge this", "detail": text, "used": used}
    verdict, _, note = text.partition(", ")
    parts = [f"Checked as {used}." if used else "", note[:1].upper() + note[1:] + "." if note else ""]
    return {"p": round(float(p), 4), "verdict": verdict, "title": verdict, "detail": " ".join(s for s in parts if s),
            "used": used}


def register_hotkey(callback, vk=ord("L")):
    """Global Ctrl+Alt+<vk> on Windows (RegisterHotKey, no extra package). callback runs on a background thread.
    Returns True if registered (False if another program owns it, or not on Windows)."""
    import sys

    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    ok = queue.Queue()

    def loop():
        user32 = ctypes.windll.user32
        ok.put(bool(user32.RegisterHotKey(None, 1, 0x0001 | 0x0002 | 0x4000, vk)))  # ALT | CONTROL | NOREPEAT
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                callback()

    threading.Thread(target=loop, daemon=True).start()
    return ok.get(timeout=2)
