"""LiveLens window: a big On/Off toggle, mode picker, region select, live score. Run: python app.py"""
import queue
import threading
import tkinter as tk
from tkinter import ttk

from capture import select_region
from livelens import MODES, Monitor, default_grab, default_scorers, warm_up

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
        ttk.Button(root, text="Select region", command=self.pick).pack(pady=4)
        self.toggle = tk.Button(root, text="OFF", font=("Arial", 22, "bold"), width=8, bg="#888", fg="white", command=self.flip)
        self.toggle.pack(pady=6)
        self.bar = ttk.Progressbar(root, length=260, maximum=100); self.bar.pack(pady=4)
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

    def start(self, mon):
        self.mon, self.on = mon, True; self.stop.clear()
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
            elif kind == "error":
                self.loading = False; self.toggle.config(text="OFF", bg="#888"); self.say(val, error=True)
            elif self.on:
                p, text = val
                self.bar["value"] = 0 if p is None else p * 100
                self.say(text if p is None else f"{text}: {p:.0%} AI (estimate, not proof)", error=text.startswith("Error"))
        self.root.after(200, self.poll)


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
