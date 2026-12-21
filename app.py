"""LiveLens window: a big On/Off toggle, mode picker, region select, live score. Run: python app.py"""
import queue
import threading
import tkinter as tk
from tkinter import ttk

from capture import grab, select_region
from livelens import MODES, Monitor, default_grab, default_scorers

INTERVAL = 1.5  # seconds between checks


class App:
    def __init__(self, root):
        self.root, self.region, self.mon, self.on = root, None, None, False
        self.q, self.stop = queue.Queue(), threading.Event()
        self.scorers = None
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
        self.label = ttk.Label(root, text="Pick a region, then turn it on", wraplength=280); self.label.pack(pady=4)
        self.poll()

    def pick(self):
        self.root.withdraw(); self.root.update()  # hide our own window so it is not captured
        self.region = select_region(self.root)
        self.root.deiconify()
        self.label.config(text="Region set" if self.region else "No region chosen")

    def flip(self):
        if not self.on:
            if not self.region and self.mode.get() != "voice":
                self.label.config(text="Select a region first"); return
            try:
                if self.scorers is None:
                    self.label.config(text="Loading models..."); self.root.update()
                    self.scorers = default_scorers()
                self.mon = Monitor(self.mode.get(), self.region, default_grab(self.mode.get()), self.scorers)
            except Exception as e:  # missing model, no internet, no OCR program
                self.label.config(text=f"Cannot start: {e}"); return
            self.on = True; self.stop.clear()
            threading.Thread(target=self.work, daemon=True).start()
            self.toggle.config(text="ON", bg="#1e90ff")
        else:
            self.on = False; self.stop.set()
            self.toggle.config(text="OFF", bg="#888")
            self.label.config(text=self.mon.summary())

    def work(self):  # runs off the UI thread so the window stays responsive
        while not self.stop.is_set():
            try:
                self.q.put(self.mon.step())
            except Exception as e:
                self.q.put((None, f"Error: {e}"))
            self.stop.wait(INTERVAL)

    def poll(self):
        while not self.q.empty():
            p, text = self.q.get()
            if self.on:
                self.bar["value"] = 0 if p is None else p * 100
                self.label.config(text=text if p is None else f"{text} ({p:.0%} AI)")
        self.root.after(200, self.poll)


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
