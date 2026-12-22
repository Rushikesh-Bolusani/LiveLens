"""Circle to check: freeze the screen, circle / scribble / tap anything, a bottom sheet slides up with the verdict.
Window code only; scoring goes through livelens.Monitor like the live mode."""
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont

import mss
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageTk

import capture  # noqa: F401  (sets DPI awareness so Tk and screen pixels match)
from livelens import Monitor, warm_up
from scoring import MIN_WORDS

FONT = "Segoe UI"
GLOW = ["#7aa7ff", "#a58bff", "#ff7eb6", "#ffb36b"]  # LiveLens' own palette, cycles along strokes and edges
VERDICT_COLOR = {"Likely AI": "#ff6b6b", "Uncertain": "#fdd663", "Likely human": "#6dd58c"}  # tuned for a dark background
CHIPS = [("auto", "Auto"), ("text", "Text"), ("image", "Image"), ("video", "Video"), ("voice", "Audio")]
BG, CARD, CARD_HI, INK, MUTED, LINK = "#131314", "#232425", "#2e2f31", "#e8eaed", "#9aa0a6", "#a8c7fa"  # dark theme
LIMITS = ("Estimates from pretrained models, not proof: never use them to accuse a person. Accuracy drops on "
          "screen-captured, compressed, edited or newer-generator content. Text detectors can wrongly flag human "
          "writing, especially short text and non-native English. Only the circled area and the playing audio are read, "
          "locally; nothing is stored. Protected video may appear black and cannot be analysed.")
SHEET_H, HANDLE = 250, 26


# ---------- pure helpers (unit tested) ----------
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
    return (l, t, l + 2 * half, t + 2 * half)


def compose(shot, box=None, dim=0.45, radius=22, inner=None):
    """Frozen screen dimmed, with the selection at full brightness inside rounded corners.
    inner: optional image to show in the selection instead of the screen (the heatmap)."""
    out = ImageEnhance.Brightness(shot).enhance(dim)
    if box:
        src = shot.copy()
        if inner is not None:
            src.paste(inner.resize((box[2] - box[0], box[3] - box[1])), box[:2])
        mask = Image.new("L", shot.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle(box, radius, fill=255)
        out.paste(src, (0, 0), mask)
    return out


def edge_glow(img, width=14):
    """Soft coloured glow along the screen edges (shown while waiting for a circle)."""
    a = np.asarray(img, np.float32)
    h, w = a.shape[:2]
    c = [np.array(Image.new("RGB", (1, 1), col).getpixel((0, 0)), np.float32) for col in GLOW]
    tx, ty = np.linspace(0, 1, w)[None, :, None], np.linspace(0, 1, h)[:, None, None]
    top, bottom = c[0] * (1 - tx) + c[1] * tx, c[3] * (1 - tx) + c[2] * tx
    left, right = c[0] * (1 - ty) + c[3] * ty, c[1] * (1 - ty) + c[2] * ty
    ramp = np.clip(1 - np.arange(width) / width, 0, 1) ** 2 * 0.85
    for band, col, sl in ((ramp[:, None, None], top, np.s_[:width]), (ramp[::-1, None, None], bottom, np.s_[h - width:]),
                          (ramp[None, :, None], left, np.s_[:, :width]), (ramp[None, ::-1, None], right, np.s_[:, w - width:])):
        a[sl] = a[sl] * (1 - band) + col * band
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def auto_mode(text):
    """Auto chip: enough readable words means check it as text, otherwise as an image."""
    return "text" if len(text.split()) >= MIN_WORDS else "image"


def sheet_shift(box, screen_h, sheet_h=SHEET_H):
    """How far to scroll the frozen screen up so the sheet does not cover the selection (0 if it fits)."""
    return 0 if box is None else max(0, box[3] + 24 - (screen_h - sheet_h))


def rrect(c, x0, y0, x1, y1, r, top_only=False, **kw):
    """Rounded rectangle on a Tk canvas (smoothed polygon)."""
    b = y1 if top_only else y1 - r
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, b, x1, y1, x1 - (0 if top_only else r), y1,
           x0 + (0 if top_only else r), y1, x0, y1, x0, b, x0, y0 + r, x0, y0]
    return c.create_polygon(pts, smooth=True, **kw)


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


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def gradient(w, h, cols):
    """Left-to-right colour gradient through `cols`."""
    x, stops = np.linspace(0, 1, w), np.linspace(0, 1, len(cols))
    c = np.array([hexrgb(k) for k in cols], float)
    row = np.stack([np.interp(x, stops, c[:, i]) for i in range(3)], -1)
    return Image.fromarray(np.repeat(row[None], h, 0).astype(np.uint8))


def pill(w, h, bg, fill=None, grad=None, ring=None, glow=0, s=4):
    """Anti-aliased rounded pill (drawn 4x and scaled down): solid `fill` or gradient `grad`,
    optional gradient `ring` border and a soft gradient `glow` halo of that many pixels around it."""
    W, H, r, pad = w * s, h * s, h * s // 2, glow * s
    out = Image.new("RGB", (W + 2 * pad, H + 2 * pad), bg)
    box = (pad, pad, pad + W - 1, pad + H - 1)
    m = Image.new("L", out.size, 0); ImageDraw.Draw(m).rounded_rectangle(box, r, fill=255)
    if glow:
        out.paste(gradient(*out.size, GLOW), (0, 0), m.filter(ImageFilter.GaussianBlur(glow * s * 0.8)).point(lambda v: int(v * 0.5)))
    if ring:
        out.paste(gradient(*out.size, ring), (0, 0), m)
        b = int(1.6 * s); m = Image.new("L", out.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((box[0] + b, box[1] + b, box[2] - b, box[3] - b), r - b, fill=255)
    out.paste(gradient(*out.size, grad) if grad else Image.new("RGB", out.size, fill), (0, 0), m)
    return out.resize((out.width // s, out.height // s), Image.LANCZOS)


class Pill(tk.Label):
    """A rounded button: text over a pill image, with a hover image and a click command."""

    def __init__(self, parent, text, command, k=1.0, style="chip", on=False, font_size=10, bold=False, enabled=True):
        font = (FONT, font_size, "bold" if bold or on else "normal")
        w = tkfont.Font(font=font).measure(text) + int(44 * k)
        h = int((46 if style == "primary" else 38) * k)
        glow = int(8 * k) if style == "primary" else 0
        looks = {"chip": (dict(fill="#1c2b4a", ring=GLOW) if on else dict(fill=CARD), dict(fill="#24365c", ring=GLOW) if on else dict(fill=CARD_HI)),
                 "primary": (dict(grad=GLOW, glow=glow), dict(grad=GLOW[1:] + GLOW[:1], glow=glow)),
                 "ghost": (dict(fill=CARD, ring=["#3c4043"] * 2), dict(fill=CARD_HI, ring=["#5f6368"] * 2))}[style]
        if not enabled:
            looks = (dict(fill="#1b1c1d"), dict(fill="#1b1c1d"))
        self.imgs = [ImageTk.PhotoImage(pill(w, h, BG, **lk)) for lk in looks]
        fg = "#0e0e10" if style == "primary" and enabled else (INK if enabled else "#5f6368")
        super().__init__(parent, image=self.imgs[0], text=text, compound="center", fg=fg, bg=BG, font=font, bd=0,
                         cursor="hand2" if enabled else "arrow")
        if enabled:
            self.bind("<Enter>", lambda e: self.config(image=self.imgs[1]))
            self.bind("<Leave>", lambda e: self.config(image=self.imgs[0]))
            self.bind("<ButtonRelease-1>", lambda e: command())


# ---------- the overlay ----------
class Circle:
    def __init__(self, app, mode="auto"):
        self.app, self.q, self.mode = app, queue.Queue(), mode
        self.points, self.box, self.crop, self.dy, self.resizing, self.sheet_up, self.about = [], None, None, 0, None, False, False
        app.hide_all()  # never capture our own windows
        with mss.MSS() as s:
            self.mon = s.monitors[1]  # shortcut: primary monitor only; loop over monitors for multi-screen users
            g = s.grab(self.mon)
        self.shot = Image.frombytes("RGB", g.size, g.bgra, "raw", "BGRX")
        self.W, self.H = self.shot.size
        self.win = win = tk.Toplevel(app.root)
        win.overrideredirect(True); win.attributes("-topmost", True)
        win.geometry(f"{self.W}x{self.H}+{self.mon['left']}+{self.mon['top']}")
        self.c = c = tk.Canvas(win, width=self.W, height=self.H, highlightthickness=0, bg="black", cursor="pencil")
        c.pack()
        self.k = win.winfo_fpixels("1i") / 96  # DPI scale: fonts scale by themselves, pixel sizes must too
        self.sheet_w, self.sheet_h = min(int(780 * self.k), self.W - 40), int(SHEET_H * self.k)
        self.set_bg(edge_glow(compose(self.shot)))
        self.close_btn()
        self.hint("Circle, scribble or tap anything to check if it's AI")
        c.bind("<ButtonPress-1>", self.press); c.bind("<B1-Motion>", self.move); c.bind("<ButtonRelease-1>", self.release)
        win.bind("<Escape>", lambda e: self.close())
        win.focus_force()
        if mode == "voice":
            self.show_sheet(); self.check()  # voice needs nothing circled
        self.poll()

    # --- drawing helpers
    def set_bg(self, img):
        self.bgimg = ImageTk.PhotoImage(img)
        self.c.delete("bg")
        self.c.create_image(0, -self.dy, image=self.bgimg, anchor="nw", tags=("bg", "screen"))
        self.c.tag_lower("bg")

    def close_btn(self):
        c = self.c
        c.create_oval(20, 20, 64, 64, fill="#202124", outline="", tags=("ui", "x"))
        c.create_text(42, 41, text="✕", fill="white", font=(FONT, 15), tags=("ui", "x"))
        c.tag_bind("x", "<ButtonRelease-1>", lambda e: self.close())

    def hint(self, text):
        c, y = self.c, self.H - 70
        c.delete("hint")
        if not text:
            return
        t = c.create_text(self.W // 2, y, text=text, fill="white", font=(FONT, 13), tags="hint")
        x0, y0, x1, y1 = c.bbox(t)
        rrect(c, x0 - 22, y0 - 12, x1 + 22, y1 + 12, 20, fill="#202124", outline="", tags="hint")
        c.tag_raise(t)

    def brackets(self):
        c, (l, t, r, b), L = self.c, self.box, 34
        c.delete("brackets")
        t, b = t - self.dy, b - self.dy
        for x, y, sx, sy in ((l, t, 1, 1), (r, t, -1, 1), (l, b, 1, -1), (r, b, -1, -1)):
            c.create_line(x + sx * L, y, x, y, x, y + sy * L, fill="white", width=6, capstyle="round", joinstyle="round",
                          tags=("brackets", "screen"))

    def corner_at(self, x, y):
        """Which corner bracket (0-3) is under the pointer, for resizing; None if none."""
        if not self.box:
            return None
        l, t, r, b = self.box
        for i, (cx, cy) in enumerate(((l, t), (r, t), (l, b), (r, b))):
            if abs(x - cx) < 30 and abs(y - cy) < 30:
                return i
        return None

    # --- pointer
    def press(self, e):
        x, y = e.x, e.y + self.dy  # screen-image coordinates
        if self.sheet_up and e.y > self.H - self.sheet_h:
            return  # clicks on the sheet belong to its buttons
        self.resizing = self.corner_at(x, y)
        if self.resizing is None:
            self.points = [(x, y)]
            self.c.delete("stroke")

    def move(self, e):
        x, y = e.x, e.y + self.dy
        if self.resizing is not None:
            l, t, r, b = self.box
            i = self.resizing
            l, r = (x, r) if i in (0, 2) else (l, x)
            t, b = (y, b) if i in (0, 1) else (t, y)
            if r - l > 40 and b - t > 40:
                self.box = (int(l), int(t), int(r), int(b)); self.brackets()
            return
        if not self.points:
            return
        x0, y0 = self.points[-1]
        self.points.append((x, y))
        col = GLOW[(len(self.points) // 6) % len(GLOW)]
        for width, fill in ((18, col), (9, "#e8f0ff"), (4, "white")):  # glow: colour halo, soft core, white centre
            self.c.create_line(x0, y0 - self.dy, x, y - self.dy, fill=fill, width=width, capstyle="round", tags="stroke")

    def release(self, e):
        if self.resizing is not None:
            self.resizing = None; self.select(self.box); return
        if not self.points:
            return
        pts, self.points = self.points + [(e.x, e.y + self.dy)], []
        moved = max(abs(p[0] - pts[0][0]) + abs(p[1] - pts[0][1]) for p in pts)
        box = tap_box(*pts[0], self.shot.size) if moved < 12 else stroke_box(pts, size=self.shot.size)
        self.c.delete("stroke")
        if box is None:
            self.hint("Draw a bigger circle around what you want to check"); return
        self.select(box)

    # --- selection, sheet and results
    def select(self, box):
        self.box, self.crop = box, self.shot.crop(box)
        self.hint("")
        self.scroll_to(sheet_shift(box, self.H, self.sheet_h))
        self.set_bg(compose(self.shot, box))
        self.brackets()
        self.show_sheet()
        self.check()

    def scroll_to(self, dy):
        if dy != self.dy:
            self.c.move("screen", 0, self.dy - dy)
            self.dy = dy

    def show_sheet(self):
        if not self.sheet_up:
            self.sheet_up = True
            self.render_sheet(title="Checking…")
            for step in range(8, -1, -1):  # slide up
                self.c.coords("sheetwin", self.sx + int(28 * self.k), self.sy + int(HANDLE * self.k) + step * 30)
                self.c.delete("sheetbg"); self.sheet_bg(step * 30)
                self.win.update(); self.win.after(12)

    def sheet_bg(self, off=0):
        w = self.sheet_w
        self.sx, self.sy = (self.W - w) // 2, self.H - self.sheet_h
        rrect(self.c, self.sx - 1, self.sy + off - 1, self.sx + w + 1, self.H + 30, 28, top_only=True, fill="#3c4043", outline="",
              tags="sheetbg")  # hairline edge
        rrect(self.c, self.sx, self.sy + off, self.sx + w, self.H + 30, 28, top_only=True, fill=BG, outline="", tags="sheetbg")
        self.c.create_line(self.W // 2 - 22, self.sy + off + 12, self.W // 2 + 22, self.sy + off + 12, fill="#5f6368",
                           width=5, capstyle="round", tags="sheetbg")
        self.c.tag_raise("sheetwin")

    def render_sheet(self, title, p=None, verdict=None, detail="", busy=True):
        c, k = self.c, self.k
        c.delete("sheetbg", "sheetwin")
        if getattr(self, "frame", None):
            self.frame.destroy()  # deleting the canvas item does not free the widgets
        w = self.sheet_w - int(56 * k)
        f = self.frame = tk.Frame(c, bg=BG)
        chips = tk.Frame(f, bg=BG); chips.pack(anchor="w", pady=(0, int(16 * k)))
        for m, name in CHIPS:
            Pill(chips, name, lambda m=m: self.set_mode(m), k, on=m == self.mode).pack(side="left", padx=(0, int(10 * k)))
        head = tk.Frame(f, bg=BG); head.pack(anchor="w", fill="x")
        tk.Label(head, text=title, font=(FONT, 20, "bold"), bg=BG, fg=VERDICT_COLOR.get(verdict, INK)).pack(side="left")
        if p is not None:
            tk.Label(head, text=f"  {p:.0%} AI", font=(FONT, 20), bg=BG, fg=MUTED).pack(side="left")
        bh = max(6, int(6 * k))
        bar = tk.Canvas(f, width=w, height=bh, bg=BG, highlightthickness=0); bar.pack(anchor="w", pady=(int(10 * k), int(10 * k)))
        self.bartrack = ImageTk.PhotoImage(pill(w, bh, BG, fill="#2a2b2d"))
        bar.create_image(0, 0, image=self.bartrack, anchor="nw")
        if busy:  # shimmer: a gradient segment sliding along the track
            seg = w // 3
            self.barseg = ImageTk.PhotoImage(pill(seg, bh, BG, grad=GLOW))
            item = bar.create_image(-seg, 0, image=self.barseg, anchor="nw")

            def slide(x=-seg):
                if bar.winfo_exists():
                    bar.coords(item, x, 0); bar.after(16, slide, x + max(4, w // 90) if x < w else -seg)
            slide()
        elif p is not None and p > 0.005:
            col = VERDICT_COLOR.get(verdict, MUTED)
            self.barfill = ImageTk.PhotoImage(pill(max(bh, int(w * p)), bh, BG, grad=[col, col]))
            bar.create_image(0, 0, image=self.barfill, anchor="nw")
        tk.Label(f, text=LIMITS if self.about else detail, font=(FONT, 10), bg=BG, fg=MUTED, wraplength=w,
                 justify="left").pack(anchor="w")
        row = tk.Frame(f, bg=BG); row.pack(anchor="w", fill="x", pady=(int(16 * k), 0))
        Pill(row, "◉  Watch live", self.live, k, style="primary", bold=True, font_size=11,
             enabled=self.box is not None or self.mode == "voice").pack(side="left", padx=(0, int(10 * k)))
        if self.box is not None and self.mode not in ("text", "voice"):
            Pill(row, "Heatmap", self.heat, k, style="ghost", font_size=11).pack(side="left")
        why = tk.Label(row, text="Estimate, not proof · " + ("Hide" if self.about else "Why?"), font=(FONT, 9),
                       bg=BG, fg=LINK, cursor="hand2")
        why.pack(side="right"); why.bind("<Button-1>", lambda e: self.toggle_about())
        self.last = (title, p, verdict, detail, busy)
        f.update_idletasks()
        self.sheet_h = f.winfo_reqheight() + int((HANDLE + 30) * k)  # fit the content, whatever the DPI
        self.sheet_bg()
        c.create_window(self.sx + int(28 * k), self.sy + int(HANDLE * k), window=f, anchor="nw", tags="sheetwin")

    def toggle_about(self):
        self.about = not self.about
        self.render_sheet(*self.last)

    def set_mode(self, m):
        self.mode = m
        if self.box or m == "voice":
            self.check()
        else:
            self.render_sheet("Circle something to check", detail=f"{dict(CHIPS)[m]} mode.", busy=False)

    def check(self):
        mode, crop = self.mode, self.crop
        self.gen = gen = getattr(self, "gen", 0) + 1  # newer selection wins: older checks' results are dropped
        self.render_sheet("Listening…" if mode in ("voice", "video") else "Checking…",
                          detail="Listening to the audio that is playing (4 s)." if mode in ("voice", "video") else "")

        def run():
            try:
                from audio_capture import record
                from livelens import default_scorers, ocr

                m = mode
                if m == "auto":
                    m = auto_mode(ocr(crop))
                self.app.scorers = self.app.scorers or default_scorers()
                warm_up(m)
                grab = {"image": lambda r: crop, "text": lambda r: crop, "voice": lambda r: record(4.0),
                        "video": lambda r: {"frame": crop, "audio": record(4.0)}}[m]
                self.q.put(("result", gen, (m, Monitor(m, None, grab, self.app.scorers).step())))
            except Exception as e:  # missing model, no OCR program, no audio device
                self.q.put(("result", gen, (mode, (None, f"Cannot check: {e}"))))
        threading.Thread(target=run, daemon=True).start()

    def heat(self):
        crop = self.crop
        self.gen = gen = self.gen + 1
        self.render_sheet("Mapping…", detail="Scoring each patch of the selection separately.")

        def run():
            from heatmap import overlay, patch_scores
            from scoring import score_image

            self.q.put(("heat", gen, overlay(crop, patch_scores(crop, score_image))))
        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        if not self.win.winfo_exists():
            return
        while not self.q.empty():
            kind, gen, val = self.q.get()
            if gen != self.gen:
                continue
            if kind == "heat":
                self.set_bg(compose(self.shot, self.box, inner=val)); self.brackets()
                self.render_sheet("Heatmap", detail="Red = patches the model finds more AI-like. Qualitative only, not proof.",
                                  busy=False)
            else:
                used, (p, text) = val
                verdict = text.split(",")[0] if p is not None else None
                note = text[len(verdict) + 2:] if verdict and "," in text else ""
                auto = f"Checked as {used}. " if self.mode == "auto" else ""
                self.render_sheet(verdict if p is not None else "Can't judge this", p, verdict,
                                  auto + (note.capitalize() + ". " if note else "") + ("" if p is not None else text), busy=False)
        self.win.after(100, self.poll)

    # --- leaving
    def live(self):
        """Hand the selection to the live monitor pill."""
        region = None
        if self.box:
            l, t, r, b = self.box
            region = {"left": self.mon["left"] + l, "top": self.mon["top"] + t, "width": r - l, "height": b - t}
        mode = self.mode
        if mode == "auto" and self.crop is not None:
            from livelens import ocr

            mode = auto_mode(ocr(self.crop))
        self.win.destroy()
        self.app.start_live(mode, region)

    def close(self):
        self.win.destroy()
        self.app.show_launcher()
