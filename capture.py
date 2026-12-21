"""Screen capture and the drag-to-select overlay (the Circle-to-Search stand-in)."""
import sys
import tkinter as tk

import mss
from PIL import Image

if sys.platform == "win32":  # make Tk and mss use the same physical pixels on scaled displays
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def grab(region):
    """region = {left, top, width, height} in screen pixels."""
    with mss.MSS() as sct:
        shot = sct.grab(region)
    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def select_region(root):
    """Dim the screen, let the user drag a box, return the region dict or None if cancelled."""
    win = tk.Toplevel(root)
    win.attributes("-fullscreen", True, "-alpha", 0.3, "-topmost", True)
    win.configure(cursor="crosshair", bg="black")
    canvas = tk.Canvas(win, bg="black", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    state = {"start": None, "rect": None, "region": None}

    def press(e):
        state["start"] = (e.x_root, e.y_root)
        state["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=2)

    def drag(e):
        x0, y0 = state["start"]
        canvas.coords(state["rect"], x0 - win.winfo_rootx(), y0 - win.winfo_rooty(), e.x, e.y)

    def release(e):
        x0, y0 = state["start"]
        left, top = min(x0, e.x_root), min(y0, e.y_root)
        w, h = abs(e.x_root - x0), abs(e.y_root - y0)
        if w > 20 and h > 20:  # ignore stray clicks
            state["region"] = {"left": left, "top": top, "width": w, "height": h}
        win.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    win.bind("<Escape>", lambda e: win.destroy())
    root.wait_window(win)
    return state["region"]
