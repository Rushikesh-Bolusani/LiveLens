"""LiveLens: Circle to check (Ctrl+Alt+L, or click the floating handle), then optionally Watch live.
Run: python app.py      Quit: right-click the handle."""
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont

import capture  # noqa: F401  (DPI awareness before any window exists)
from PIL import ImageTk

from circle import BG, FONT, GLOW, VERDICT_COLOR, Circle, pill, register_hotkey, rrect
from livelens import Monitor, default_grab, default_scorers, spectrogram, warm_up
from scoring import UNCERTAIN

INTERVAL = 1.5  # seconds between live checks
KEY = "#010203"  # transparent colour: rounded window corners and the outline's inside are see-through and click-through


def pill_place(region, screen, size, margin=24):
    """Where the live pill goes: bottom centre, unless that would cover the watched region; then top centre."""
    (sw, sh), (w, h) = screen, size
    x, y = (sw - w) // 2, sh - h - 90
    if region and not (y > region["top"] + region["height"] or y + h < region["top"]
                       or x > region["left"] + region["width"] or x + w < region["left"]):
        y = margin
    return x, y


def floating(root, w, h, x, y):
    """A borderless, always-on-top window with see-through corners."""
    win = tk.Toplevel(root)
    win.overrideredirect(True); win.attributes("-topmost", True)
    win.configure(bg=KEY); win.attributes("-transparentcolor", KEY)
    win.geometry(f"{w}x{h}+{x}+{y}")
    c = tk.Canvas(win, width=w, height=h, bg=KEY, highlightthickness=0)
    c.pack()
    return win, c


def draggable(win, widget, on_click=None):
    """Drag the window by `widget`; a press without movement counts as a click."""
    st = {}

    def press(e):
        st.update(x=e.x_root, y=e.y_root, wx=win.winfo_x(), wy=win.winfo_y(), moved=False)

    def move(e):
        dx, dy = e.x_root - st["x"], e.y_root - st["y"]
        if abs(dx) + abs(dy) > 4:
            st["moved"] = True
        win.geometry(f"+{st['wx'] + dx}+{st['wy'] + dy}")

    def release(e):
        if not st.get("moved") and on_click:
            on_click()
    widget.bind("<ButtonPress-1>", press); widget.bind("<B1-Motion>", move); widget.bind("<ButtonRelease-1>", release)


class App:
    def __init__(self, root):
        self.root, self.q, self.scorers, self.live = root, queue.Queue(), None, None
        root.withdraw()  # no main window: the handle, the overlay and the live pill are the whole UI
        self.hotkey = register_hotkey(lambda: self.q.put(("circle", None)))  # hotkey thread -> UI thread via queue
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        label = "◎  Circle to check" + ("   Ctrl+Alt+L" if self.hotkey else "")
        font = (FONT, 11, "bold")
        k = root.winfo_fpixels("1i") / 96
        w, h = tkfont.Font(font=font).measure(label) + int(44 * k), int(44 * k)  # fits the text at any DPI
        self.handle, c = floating(root, w, h, (sw - w) // 2, sh - int(110 * k))
        self.handle_img = ImageTk.PhotoImage(pill(w, h, KEY, fill=BG, ring=GLOW))
        c.create_image(0, 0, image=self.handle_img, anchor="nw")
        c.create_text(w // 2, h // 2, text=label, fill="white", font=font)
        draggable(self.handle, c, self.open_circle)
        menu = tk.Menu(root, tearoff=0)
        menu.add_command(label="Check voice (no circle)", command=lambda: self.open_circle("voice"))
        menu.add_command(label="Quit LiveLens", command=root.destroy)
        c.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))
        self.poll()

    # windows
    def hide_all(self):
        for w in (self.handle, *(self.live.windows() if self.live else ())):
            w.withdraw()
        self.root.update()

    def show_launcher(self):
        if self.live:
            for w in self.live.windows():
                w.deiconify()
        else:
            self.handle.deiconify()

    def open_circle(self, mode="auto"):
        if not any(getattr(w, "circle", False) for w in self.root.winfo_children()):
            Circle(self, mode).win.circle = True  # one overlay at a time

    def start_live(self, mode, region):
        if self.live:
            self.live.close()
        if region is None and mode != "voice":
            self.handle.deiconify(); return  # nothing to watch: circle something first
        self.live = Live(self, mode, region)

    def poll(self):
        while not self.q.empty():
            kind, _ = self.q.get()
            if kind == "circle":
                self.open_circle()
        self.root.after(150, self.poll)


class Live:
    """The live monitor: a glowing outline around the watched region and a small floating pill with the verdict."""
    W, H = 440, 132

    def __init__(self, app, mode, region):
        self.app, self.mode, self.region, self.q, self.stop = app, mode, region, queue.Queue(), threading.Event()
        self.mon, self.on, self.closed = None, False, False
        root = app.root
        self.outline = None
        if region:  # drawn just outside the region so it is never captured
            m = 7
            ow, oh = region["width"] + 2 * m, region["height"] + 2 * m
            self.outline, oc = floating(root, ow, oh, region["left"] - m, region["top"] - m)
            for i, (wd, col) in enumerate(((6, GLOW[1]), (3, "white"))):
                rrect(oc, 3, 3, ow - 3, oh - 3, 18, fill="", outline=col, width=wd)
        h = self.H + (64 if mode in ("voice", "video") else 0)
        self.k = k = root.winfo_fpixels("1i") / 96  # drawn in 96-dpi units, then scaled once in render()
        x, y = pill_place(region, (root.winfo_screenwidth(), root.winfo_screenheight()), (int(self.W * k), int(h * k)))
        self.win, self.c = floating(root, int(self.W * k), int(h * k), x, y)
        self.h = h
        draggable(self.win, self.c)
        self.render("Loading models…", None, "First start can take a minute.")
        threading.Thread(target=self.load, daemon=True).start()
        self.poll()

    def windows(self):
        return [w for w in (self.win, self.outline) if w is not None]

    # drawing
    def render(self, title, p, sub, verdict=None, stopped=False):
        c, w, h = self.c, self.W, self.h
        c.delete("all")
        rrect(c, 1, 1, w - 1, h - 1, 26, fill=BG, outline="#3c4043")
        dot = VERDICT_COLOR.get(verdict, "#9aa0a6" if stopped else GLOW[0])
        c.create_oval(20, 22, 32, 34, fill=dot, outline="")
        c.create_text(42, 28, anchor="w", text=title + ("" if p is None else f"  {p:.0%} AI"), fill="white",
                      font=(FONT, 13, "bold"))
        c.create_text(20, 52, anchor="w", text=sub, fill="#c4c7c5", font=(FONT, 9), width=(w - 40) * self.k)
        # timeline: smoothed scores, uncertain band shaded
        x0, y0, tw, th = 20, 68, w - 40, 40
        c.create_rectangle(x0, y0, x0 + tw, y0 + th, fill="#2b2b2b", outline="")
        c.create_rectangle(x0, y0 + th * (1 - UNCERTAIN[1]), x0 + tw, y0 + th * (1 - UNCERTAIN[0]), fill="#3a3a3a", outline="")
        pts = [q for _, q in (self.mon.timeline if self.mon else [])][-60:]
        if len(pts) > 1:
            c.create_line(*[v for i, q in enumerate(pts) for v in (x0 + i * tw / (len(pts) - 1), y0 + th * (1 - q))],
                          fill=GLOW[0], width=2)
        if self.mon is not None and self.mon.last_audio is not None:
            from PIL import ImageTk

            self.spec = ImageTk.PhotoImage(spectrogram(*self.mon.last_audio, size=(int(tw * self.k), int(54 * self.k))))
            c.create_image(x0, 116, image=self.spec, anchor="nw")
        # buttons: stop / close, and circle again
        bx = w - 30
        c.create_oval(bx - 16, 12, bx + 16, 44, fill="#d93025" if not stopped else "#3c4043", outline="", tags="b1")
        c.create_text(bx, 28, text="■" if not stopped else "✕", fill="white", font=(FONT, 11), tags="b1")
        c.tag_bind("b1", "<ButtonRelease-1>", lambda e: self.close() if stopped else self.halt())
        c.create_oval(bx - 56, 12, bx - 24, 44, fill="#3c4043", outline="", tags="b2")
        c.create_text(bx - 40, 28, text="◎", fill="white", font=(FONT, 13), tags="b2")
        c.tag_bind("b2", "<ButtonRelease-1>", lambda e: self.app.open_circle())
        c.create_text(w - 20, h - 10, anchor="se", text="estimate, not proof", fill="#80868b", font=(FONT, 8))
        c.scale("all", 0, 0, self.k, self.k)  # images keep their place; the spectrogram is already made at scaled size

    # engine
    def load(self):  # off the UI thread: model loading must not freeze anything
        try:
            self.app.scorers = self.app.scorers or default_scorers()
            warm_up(self.mode)
            self.q.put(("ready", Monitor(self.mode, self.region, default_grab(self.mode), self.app.scorers)))
        except Exception as e:  # missing model, no OCR program, no audio device
            self.q.put(("error", f"Cannot start: {e}"))

    def work(self):
        while not self.stop.is_set():
            try:
                self.q.put(("score", self.mon.step()))
            except Exception as e:
                self.q.put(("score", (None, f"Error: {e}")))
            self.stop.wait(INTERVAL)

    def poll(self):
        if self.closed:
            return
        while not self.q.empty():
            kind, val = self.q.get()
            if kind == "ready" and not self.stop.is_set():
                self.mon, self.on = val, True
                threading.Thread(target=self.work, daemon=True).start()
                self.render("Watching…", None, f"Live {self.mode} check, every {INTERVAL:g} s")
            elif kind == "error":
                self.render("Can't start", None, val, stopped=True); self.stop.set()
            elif kind == "score" and self.on:
                p, text = val
                verdict = text.split(",")[0] if p is not None else None
                self.render(verdict or "Nothing to judge", p, text if p is None else (text[len(verdict) + 2:] or f"Live {self.mode} check"),
                            verdict)
        self.win.after(200, self.poll)

    def halt(self):
        """OFF: stop capturing, keep the timeline and show the summary until the pill is closed."""
        self.stop.set(); self.on = False
        if self.outline:
            self.outline.destroy(); self.outline = None
        self.render("Stopped", None, self.mon.summary() if self.mon else "Stopped before the first check.", stopped=True)

    def close(self):
        self.stop.set(); self.closed = True
        for w in self.windows():
            w.destroy()
        self.app.live = None
        self.app.handle.deiconify()


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
