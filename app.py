"""LiveLens: Circle to check (Ctrl+Alt+L, or click the floating launcher), then optionally keep checking live.
Run: python app.py      Quit: hover the launcher and press its x.
The UI is HTML/CSS in ui/ shown with pywebview (Edge WebView2); this file is the bridge to the local engine."""
import base64
import ctypes
import io
import json
import math
import sys
import threading
import time
from pathlib import Path

import mss
import webview
from PIL import Image

import capture  # noqa: F401  (DPI awareness before any window exists)
import feedback
from circle import LIMITS, adjust_box, auto_mode, moving, live_verb, parse_result, register_hotkey, select_box
from livelens import Monitor, decide_early, default_grab, default_scorers, ocr, spectrogram, warm_up
from scoring import UNCERTAIN

UI = Path(__file__).parent / "ui"
INTERVAL = 1.5  # seconds between live checks
LISTEN = 6.0  # seconds captured per audio/video check: two 4 s windows averaged, which damps single-window spikes
AUDIO_NOTE = "The voice model judges speech; music, noise and phone-quality audio can mislead it."
LAUNCHER, PILL = (300, 52), (392, 190)  # logical (96-dpi) window sizes; audio modes add a spectrogram row
LABEL = {"auto": "Auto", "text": "Text", "image": "Image", "video": "Video", "voice": "Audio"}


def pill_place(region, screen, size, margin=24):
    """Where the live pill goes: bottom centre, unless that would cover the watched region; then top centre."""
    (sw, sh), (w, h) = screen, size
    x, y = (sw - w) // 2, sh - h - 90
    if region and not (y > region["top"] + region["height"] or y + h < region["top"]
                       or x > region["left"] + region["width"] or x + w < region["left"]):
        y = margin
    return x, y


def data_url(img, fmt="JPEG", quality=90):
    """In-memory image -> data: URL for the web view (captures never touch the disk)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, fmt, quality=quality)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def place(win, x, y, w, h, rounded=False):
    """Put a window at logical (96-dpi) bounds; rounded = Windows 11's own corner rounding, else square.
    The size given at creation comes out wrong on scaled displays, but resize()/move() after load are exact
    (measured: 600x150 -> 600x150 CSS px at 150%). A custom SetWindowRgn pill does not clip the WebView2 content
    (measured), so the corners come from DWM, with its grey border turned off; the pages use a matching 8 px radius."""
    win.events.loaded.wait(15)  # the native window exists only after the page has loaded once
    if win.native is None:
        return
    win.resize(int(w), int(h))
    win.move(int(x), int(y))
    hwnd, dwm = int(win.native.Handle.ToInt64()), ctypes.windll.dwmapi.DwmSetWindowAttribute
    try:  # Windows 11 only; older Windows just keeps square corners
        dwm(hwnd, 33, ctypes.byref(ctypes.c_int(2 if rounded else 1)), 4)  # DWMWA_WINDOW_CORNER_PREFERENCE: ROUND / DONOTROUND
        dwm(hwnd, 34, ctypes.byref(ctypes.c_uint(0xFFFFFFFE)), 4)  # DWMWA_BORDER_COLOR: none
    except OSError:
        pass


class Api:
    """Methods called from the pages (window.pywebview.api.*). Private attributes are not exposed to JS."""

    def __init__(self):
        self._k = ctypes.windll.user32.GetDpiForSystem() / 96
        with mss.MSS() as s:
            self._mon = s.monitors[1]  # shortcut: primary monitor only; loop over monitors for multi-screen users
        self._screen = (int(self._mon["width"] / self._k), int(self._mon["height"] / self._k))  # logical size
        self._shot = self._crop = self._box = None
        self._scorers, self._warm, self._lock = None, set(), threading.Lock()
        self._live, self._stop, self._opening, self._feed = None, threading.Event(), False, None
        self._ov = self._pill = self._launcher = None
        self._on, self._tray, self._placed = True, None, False
        self._fb = {"ov": None, "pill": None}  # pending 'Wrong?' correction per window: (mode, p, features), memory only

    # ---------- helpers
    def _stage(self, text):
        self._ov.evaluate_js(f"stage({json.dumps(text)})")

    def _ready(self, mode, stage=None):
        with self._lock:  # one model load at a time, even if the user switches chips quickly
            if self._scorers is None:
                stage and stage("Loading detectors (first time only)…")
                self._scorers = default_scorers()
            if mode not in self._warm:
                stage and stage(f"Loading the {LABEL[mode].lower()} detector…")
                warm_up(mode)
                self._warm.add(mode)
        return self._scorers

    # ---------- overlay
    def _fit_overlay(self):
        m, k = self._mon, self._k
        place(self._ov, m["left"] / k, m["top"] / k, math.ceil(m["width"] / k), math.ceil(m["height"] / k))
        if self._ov.native is not None:  # WDA_EXCLUDEFROMCAPTURE: frames of a playing video are grabbed through the overlay
            ctypes.windll.user32.SetWindowDisplayAffinity(int(self._ov.native.Handle.ToInt64()), 0x11)

    def open_circle(self):
        if self._opening:
            return
        self._opening = True
        self._stop_feed()
        try:
            for w in (self._launcher, self._pill, self._ov):  # the overlay too: re-opening must not capture itself
                w.hide()
            time.sleep(0.25)  # let the windows disappear so they are not in the screenshot
            with mss.MSS() as s:
                g = s.grab(self._mon)
                time.sleep(0.25)  # a second grab: what changed in between is moving (video), for the Auto chip
                g2 = s.grab(self._mon)
            self._shot, self._crop, self._box = Image.frombytes("RGB", g.size, g.bgra, "raw", "BGRX"), None, None
            self._shot2 = Image.frombytes("RGB", g2.size, g2.bgra, "raw", "BGRX")
            self._ov.evaluate_js(f"start({json.dumps(data_url(self._shot))}, {json.dumps(LIMITS)})")
            self._fit_overlay()  # after the grab: resizing makes the window visible
            self._ov.show()
        finally:
            self._opening = False

    def select(self, points, dpr):
        """Pointer gesture in CSS pixels -> selection box in CSS pixels (None if too small)."""
        self._stop_feed()
        box = select_box([(x * dpr, y * dpr) for x, y in points], self._shot.size)
        if box is None:
            return None
        self._box, self._crop = box, self._shot.crop(box)
        return [v / dpr for v in box]

    def resize(self, box, dpr):
        """Selection box after dragging its edges (CSS pixels) -> clamped box in CSS pixels (None if too small)."""
        self._stop_feed()
        b = adjust_box([v * dpr for v in box], self._shot.size)
        if b is None:
            return None
        self._box, self._crop = b, self._shot.crop(b)
        return [v / dpr for v in b]

    def _pending(self, where, mode, r):
        """Keep the features behind result r until the user answers 'Wrong?' or the window closes; r['fb'] = offer it."""
        feat = feedback.take(mode)
        self._fb[where] = (mode, r["p"], feat) if r["p"] is not None and feat is not None else None
        r["fb"] = self._fb[where] is not None
        return r

    def feedback_consent(self):
        return feedback.consent()

    def correct(self, label, save, where):
        """'Wrong?' answer from a page: label 0 = made by a person, 1 = AI-made; save = the one-time consent answer
        (None once it was given). Returns True when the correction was saved."""
        if save is not None:
            feedback.set_consent(save)
        fb, self._fb[where] = self._fb.get(where), None
        return bool(fb) and feedback.record(fb[0], fb[1], label, fb[2])

    def check(self, mode):
        r = self._check(mode)
        return self._pending("ov", r.get("used") or mode, r)

    def _check(self, mode):
        crop = self._crop
        if crop is None and mode != "voice":
            return parse_result(None, "Circle something first.")
        try:
            m = mode
            if m == "auto":
                self._stage("Reading the selection…")
                motion = moving(crop, self._shot2.crop(self._box))
                m = auto_mode("" if motion else ocr(crop), crop, motion)
            if m not in ("voice", "video"):
                self._stop_feed()
            scorers = self._ready(m, self._stage)
            from audio_capture import record

            if m in ("voice", "video"):  # watch / listen only until the answer is clear (livelens.decide_early)
                from capture import grab

                self._start_feed()  # the video keeps playing inside the selection while it is analysed

                region = self._region()
                p, note, _, clip = decide_early(m, lambda: grab(region), record, scorers, self._stage)
                text = note if p is None else f"{Monitor(m, None, None, scorers).verdict(p)}, {note}"
                r = parse_result(p, text, used=m if mode == "auto" else None)
                if clip is not None and clip[0] is not None:
                    r["spec"] = data_url(spectrogram(*clip, size=(1280, 128)), "PNG")
                    if p is not None and (m == "voice" or "video + audio" in note):  # only when speech was judged
                        r["detail"] = " ".join(s for s in (r["detail"], AUDIO_NOTE) if s)
                return r

            def hear():
                words = "Listening to what's playing" if m == "voice" else "Watching the frame, listening to its sound"
                self._ov.evaluate_js(f"listen({LISTEN}, {json.dumps(words)})")
                return record(LISTEN)

            if m in ("text", "image"):
                self._stage("Reading the text and scoring it…" if m == "text" else "Looking for generator traces…")
            grab = {"image": lambda r: crop, "text": lambda r: crop, "voice": lambda r: hear(),
                    "video": lambda r: {"frame": crop, "audio": hear()}}[m]
            mon = Monitor(m, None, grab, scorers)
            r = parse_result(*mon.step(), used=m if mode == "auto" else None)
            if mon.last_audio is not None and mon.last_audio[0] is not None:
                r["spec"] = data_url(spectrogram(*mon.last_audio, size=(1280, 128)), "PNG")
            heard = mon.last_audio is not None and mon.last_audio[0] is not None
            if m in ("voice", "video") and r["p"] is not None and heard:  # the speech caveat only when sound was judged
                r["detail"] = " ".join(s for s in (r["detail"], AUDIO_NOTE) if s)
            return r
        except Exception as e:  # missing model, no OCR program, no audio device
            return parse_result(None, f"Cannot check: {e}")

    def _start_feed(self, fps=15):
        """Mirror the circled screen area into the selection (~15 fps) until the overlay closes or the selection
        changes: the overlay is excluded from capture, so the frames are the live video, not the frozen screenshot."""
        self._stop_feed()
        region, stop = self._region(), threading.Event()
        if region is None:
            return
        dpr = self._k

        def run():
            with mss.MSS() as s:
                while not stop.is_set():
                    t0 = time.time()
                    g = s.grab(region)
                    im = Image.frombytes("RGB", g.size, g.bgra, "raw", "BGRX")
                    im = im.resize((max(1, round(im.width / dpr)), max(1, round(im.height / dpr))))  # CSS size: less to send
                    if not stop.is_set():
                        self._ov.evaluate_js(f"feed({json.dumps(data_url(im, quality=75))})")
                    stop.wait(max(0.0, 1 / fps - (time.time() - t0)))

        self._feed = stop
        threading.Thread(target=run, daemon=True).start()

    def _stop_feed(self):
        if self._feed is not None:
            self._feed.set()
            self._feed = None
            self._ov.evaluate_js("feed(null)")

    def heatmap(self):
        from heatmap import overlay, patch_scores
        from scoring import score_image

        self._ready("image")
        return data_url(overlay(self._crop, patch_scores(self._crop, score_image)))

    def close(self):
        self._stop_feed()
        self._ov.evaluate_js("document.getElementById('shot').removeAttribute('src')")
        self._ov.hide()
        self._shot = self._shot2 = self._crop = None  # drop the captures (Rule 5: nothing kept)
        self._fb["ov"] = None
        feedback.forget()
        self._pill.show() if self._live else self._show_launcher()

    # ---------- live
    def _region(self):
        """The selection in screen pixels (None before anything is circled)."""
        if not self._box:
            return None
        l, t, r, b = self._box
        return {"left": self._mon["left"] + l, "top": self._mon["top"] + t, "width": r - l, "height": b - t}

    def watch(self, mode):
        region = self._region()
        if mode == "auto":
            mode = auto_mode(ocr(self._crop), self._crop, moving(self._crop, self._shot2.crop(self._box))) if self._crop is not None else "image"
        if region is None and mode != "voice":
            return
        self.close_live(show_launcher=False)
        self._stop_feed()
        self._ov.hide()
        self._shot = self._crop = None
        size = (PILL[0], PILL[1] + (64 if mode in ("voice", "video") else 0))
        logical = region and {k: v / self._k for k, v in region.items()}
        x, y = pill_place(logical, self._screen, size)
        place(self._pill, self._mon["left"] / self._k + x, self._mon["top"] / self._k + y, *size, rounded=True)
        self._pill.evaluate_js(f"setup({json.dumps(f'{live_verb(mode)} · {LABEL[mode]}')}, {json.dumps(list(UNCERTAIN))})")
        self._pill.show()
        self._stop = stop = threading.Event()
        self._live = threading.Thread(target=self._run_live, args=(mode, region, stop), daemon=True)
        self._live.start()

    def _run_live(self, mode, region, stop):
        try:
            mon = Monitor(mode, region, default_grab(mode), self._ready(mode))
        except Exception as e:
            self._pill.evaluate_js(f"update({json.dumps(parse_result(None, f'Cannot start: {e}'))})")
            return
        self._monitor = mon
        while not stop.is_set():
            try:
                r = parse_result(*mon.step())
            except Exception as e:
                r = parse_result(None, f"Error: {e}")
            self._pending("pill", mode, r)
            r["series"] = [q for _, q in mon.timeline][-60:]
            if mon.last_audio is not None:
                r["spec"] = data_url(spectrogram(*mon.last_audio, size=(360, 52)), "PNG")
            if not stop.is_set():
                self._pill.evaluate_js(f"update({json.dumps(r)})")
            stop.wait(INTERVAL)

    def stop_live(self):
        self._stop.set()
        mon = getattr(self, "_monitor", None)
        self._pill.evaluate_js(f"halted({json.dumps(mon.summary() if mon else 'Stopped before the first check.')})")

    def close_live(self, show_launcher=True):
        self._stop.set()
        self._live = self._monitor = None
        self._fb["pill"] = None
        self._pill.hide()
        if show_launcher:
            self._show_launcher()

    # ---------- on/off toggle (tray icon)
    def _show_launcher(self):
        if not self._placed:  # first show after a --tray start: size and place it (resizing also shows it)
            sw, sh = self._screen
            lw, lh = LAUNCHER
            place(self._launcher, (sw - lw) // 2, sh - lh - 110, lw, lh, rounded=True)  # clear of the taskbar
            self._placed = True
        self._launcher.show()

    def toggle(self):
        """Off: close everything and ignore the hotkey. On: bring the launcher back."""
        self._on = not self._on
        if self._on:
            self._show_launcher()
        else:
            self.close_live(show_launcher=False)
            self._stop_feed()
            self._ov.hide()
            self._shot = self._shot2 = self._crop = None  # Rule 5: nothing kept
            self._fb["ov"] = None
            feedback.forget()
            self._launcher.hide()
        self._tray and self._tray.set(self._on)

    def circle_now(self):
        if not self._on:
            self.toggle()
        threading.Thread(target=self.open_circle, daemon=True).start()

    def quit(self):
        self._stop.set()
        self._tray and self._tray.close()
        for w in (self._ov, self._pill, self._launcher):
            w.destroy()


def single_instance():
    """True if this is the only LiveLens. Otherwise ask the running one to show its launcher and return False."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)  # own instance: GetLastError is read reliably
    k.CreateMutexW.restype = k.OpenEventW.restype = ctypes.c_void_p
    global _MUTEX
    _MUTEX = k.CreateMutexW(None, False, "LiveLens.single")  # kept for the life of the process
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        ev = k.OpenEventW(0x0002, False, "LiveLens.show")  # EVENT_MODIFY_STATE
        ev and k.SetEvent(ctypes.c_void_p(ev))
        return False
    return True


def wait_for_show(api):
    """Second launches (desktop icon, Start menu) signal this event: bring the launcher up."""
    k = ctypes.WinDLL("kernel32")
    k.CreateEventW.restype = ctypes.c_void_p
    ev = ctypes.c_void_p(k.CreateEventW(None, False, False, "LiveLens.show"))  # auto-reset
    while k.WaitForSingleObject(ev, 0xFFFFFFFF) == 0:
        api._on or api.toggle()
        api._show_launcher()


def main():
    if not single_instance():
        return
    api = Api()
    sw, sh = api._screen
    common = dict(js_api=api, frameless=True, on_top=True, background_color="#0E0E11", min_size=(40, 40))  # default min is 200x100: it made the 52-px launcher a tall box
    tray_only = "--tray" in sys.argv  # started with Windows: only the tray icon and Ctrl+Alt+L, no launcher yet
    api._launcher = webview.create_window("LiveLens", str(UI / "launcher.html"), width=LAUNCHER[0], height=LAUNCHER[1],
                                          x=(sw - LAUNCHER[0]) // 2, y=sh - LAUNCHER[1] - 72, hidden=tray_only, **common)
    api._pill = webview.create_window("LiveLens live", str(UI / "pill.html"), width=PILL[0], height=PILL[1], hidden=True,
                                      **common)
    api._ov = webview.create_window("LiveLens circle", str(UI / "overlay.html"), width=sw, height=sh, x=0, y=0,
                                    hidden=True, easy_drag=False, **common)

    def started():
        if not tray_only:
            api._show_launcher()
        threading.Thread(target=wait_for_show, args=(api,), daemon=True).start()
        if not register_hotkey(lambda: api._on and threading.Thread(target=api.open_circle, daemon=True).start()):
            api._launcher.evaluate_js("nokey()")  # another program owns Ctrl+Alt+L: the launcher still works
        try:
            from tray import Tray

            api._tray = Tray(UI, api.toggle, api.circle_now, api.quit)
        except Exception as e:  # no tray is not fatal: the launcher and hotkey still work
            print("tray icon unavailable:", e)

    webview.start(started)


if __name__ == "__main__":
    main()
