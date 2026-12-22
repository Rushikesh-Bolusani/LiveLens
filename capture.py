"""Screen capture. The circle-to-check overlay is in circle.py."""
import sys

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
