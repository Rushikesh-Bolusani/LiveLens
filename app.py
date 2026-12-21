"""LiveLens window: a big On/Off toggle, mode picker, region select, live score. Run: python app.py"""
import queue
import threading
import tkinter as tk
from tkinter import ttk

from capture import select_region
from livelens import MODES, Monitor, default_grab, default_scorers, warm_up
from scoring import UNCERTAIN

INTERVAL = 1.5  # seconds between checks
LIMITS = ("Estimates from pretrained models, not proof: never use them to accuse a person. Accuracy drops on "
          "screen-captured, compressed, edited or newer-generator content. Text detectors can wrongly flag human "
          "writing, especially short text and non-native English. Only the selected region and the playing audio are "
          "read, locally; nothing is stored. Protected video may appear black and cannot be analysed.")


class App:
    def __init__(self, root):
        self.root, self.region, self.mon, self.on = root, None, None, False
        self.q, self.stop = queue.Queue(), threading.Event()
        self.scorers, self.loading = None, False
        root.title("LiveLens")
        root.attributes("-topmost", True)  # stays above the video or page being checked
        self.mode = tk.StringVar(value="image")
        row = ttk.Frame(root, padding=8); row.pack()
        for m, ready in MODES.items():
            ttk.Radiobutton(row, text=m if ready else f"{m} (soon)", value=m, variable=self.mode,
                            state="normal" if ready else "disabled").pack(side="left", padx=4)
        btns = ttk.Frame(root); btns.pack(pady=4)
        ttk.Button(btns, text="Select region", command=self.pick).pack(side="left", padx=4)
        ttk.Button(btns, text="Heatmap (image)", command=self.heat).pack(side="left", padx=4)
        self.toggle = tk.Button(root, text="OFF", font=("Arial", 22, "bold"), width=8, bg="#888", fg="white", command=self.flip)
        self.toggle.pack(pady=6)
        self.bar = ttk.Progressbar(root, length=260, maximum=100); self.bar.pack(pady=4)
        self.chart = tk.Canvas(root, width=280, height=60, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.chart.pack(pady=2)
        self.spec = tk.Label(root, bd=0); self.spec.pack(pady=2)  # spectrogram (voice / video only)
        self.label = tk.Label(root, text="Pick a region, then turn it on (Voice needs no region)", wraplength=300)
        self.label.pack(pady=4)
        tk.Label(root, text=LIMITS, wraplength=300, fg="#555", font=("Arial", 7), justify="left").pack(padx=8, pady=(2, 8))
        self.poll()

    def say(self, text, error=False):
        self.label.config(text=text, fg="#c00" if error else "black")

    def pick(self):
        self.root.withdraw(); self.root.update()  # hide our own window so it is not captured
        self.region = select_region(self.root)
        self.root.deiconify()
        self.say("Region set" if self.region else "No region chosen")

    def heat(self):
        """One-off patch heatmap of the selected region (image detector). Qualitative only."""
        if not self.region:
            self.say("Select a region first"); return
        self.say("Computing heatmap...")

        def run():
            try:
                from capture import grab
                from heatmap import overlay, patch_scores
                from scoring import score_image

                img = grab(self.region)
                self.q.put(("heat", (overlay(img, patch_scores(img, score_image)), score_image(img))))
            except Exception as e:
                self.q.put(("error", f"Heatmap failed: {e}"))
        threading.Thread(target=run, daemon=True).start()

    def show_heat(self, img, whole):
        from PIL import ImageTk

        win = tk.Toplevel(self.root); win.title("LiveLens heatmap (qualitative, estimate)")
        img = img.copy(); img.thumbnail((800, 600))
        win.photo = ImageTk.PhotoImage(img)  # keep a reference or Tk drops the image
        tk.Label(win, image=win.photo).pack()
        tk.Label(win, text=f"Whole region: {whole:.0%} AI. Red = patches the model scores as more AI-like. "
                           "Not proof, and not checked against edit masks.", wraplength=780).pack(pady=4)
        self.say("Heatmap shown")

    def flip(self):
        if self.loading:
            return
        if self.on:
            self.on = False; self.stop.set()
            self.toggle.config(text="OFF", bg="#888")
            self.say(self.mon.summary()); return
        if not self.region and self.mode.get() != "voice":
            self.say("Select a region first"); return
        self.loading = True
        self.toggle.config(text="...", bg="#888"); self.say("Loading models... (first time can take a minute)")
        threading.Thread(target=self.load, args=(self.mode.get(),), daemon=True).start()

    def load(self, mode):  # off the UI thread: model loading must not freeze the window
        try:
            self.scorers = self.scorers or default_scorers()
            warm_up(mode)
            self.q.put(("ready", Monitor(mode, self.region, default_grab(mode), self.scorers)))
        except Exception as e:  # missing model, no internet, no OCR program, no audio device
            self.q.put(("error", f"Cannot start: {e}"))

    def draw(self):
        """Timeline of smoothed scores (last 60 checks); the shaded strip is the uncertain band."""
        c, w, h = self.chart, 280, 60
        c.delete("all")
        c.create_rectangle(0, h * (1 - UNCERTAIN[1]), w, h * (1 - UNCERTAIN[0]), fill="#eee", outline="")
        pts = [p for _, p in (self.mon.timeline if self.mon else [])][-60:]
        if len(pts) > 1:
            xy = [v for i, p in enumerate(pts) for v in (i * w / (len(pts) - 1), h * (1 - p))]
            c.create_line(*xy, fill="#1e90ff", width=2)
        c.create_text(4, 2, anchor="nw", text="AI", fill="#999", font=("Arial", 7))
        c.create_text(4, h - 2, anchor="sw", text="human", fill="#999", font=("Arial", 7))

    def start(self, mon):
        self.mon, self.on = mon, True; self.stop.clear(); self.draw()  # new ON clears the old timeline
        threading.Thread(target=self.work, daemon=True).start()
        self.toggle.config(text="ON", bg="#1e90ff"); self.say("Running...")

    def work(self):  # runs off the UI thread so the window stays responsive
        while not self.stop.is_set():
            try:
                self.q.put(("score", self.mon.step()))
            except Exception as e:
                self.q.put(("score", (None, f"Error: {e}")))
            self.stop.wait(INTERVAL)

    def poll(self):
        while not self.q.empty():
            kind, val = self.q.get()
            if kind == "ready":
                self.loading = False; self.start(val)
            elif kind == "heat":
                self.show_heat(*val)
            elif kind == "error":
                self.loading = False; self.toggle.config(text="OFF", bg="#888"); self.say(val, error=True)
            elif self.on:
                p, text = val
                self.bar["value"] = 0 if p is None else p * 100
                self.say(text if p is None else f"{text}: {p:.0%} AI (estimate, not proof)", error=text.startswith("Error"))
                self.draw()
                if self.mon.last_audio is not None:
                    from PIL import ImageTk

                    from livelens import spectrogram

                    self.spec.photo = ImageTk.PhotoImage(spectrogram(*self.mon.last_audio))
                    self.spec.config(image=self.spec.photo)
        self.root.after(200, self.poll)


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
