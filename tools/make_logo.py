"""Draw the LiveLens logo: an open, hand-drawn-style circle (Circle to Check) in the app's gradient, with a lens
dot, on a dark rounded tile. Writes ui/livelens.png, ui/livelens.ico and ui/livelens_off.ico (grey, toggle off).
Run: python tools/make_logo.py"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

UI = Path(__file__).resolve().parent.parent / "ui"
N = 1024  # drawn large, downsampled per icon size
STOPS = ["#4F8CFF", "#8B6CFF", "#E25AA8", "#FF9A4D"]  # tokens.css --grad


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def logo(on=True):
    y, x = np.mgrid[0:N, 0:N] + 0.5
    c = N / 2
    ang = (np.degrees(np.arctan2(y - c, x - c)) + 45 + 360) % 360  # 0 deg at the upper right (the gap), clockwise
    r = np.hypot(x - c, y - c)
    t = ang / 360 * (len(STOPS) - 1)
    i = np.clip(t.astype(int), 0, len(STOPS) - 2)
    f = (t - i)[..., None]
    cols = np.stack([rgb(s) for s in STOPS])
    ring_rgb = cols[i] * (1 - f) + cols[i + 1] * f
    if not on:
        ring_rgb = ring_rgb.mean(-1, keepdims=True).repeat(3, -1) * 0.75
    R, W, GAP = N * 0.30, N * 0.085, 34  # ring radius, stroke width, open gap (degrees) where the gradient wraps
    ring = np.clip(W / 2 - np.abs(r - R) + 0.5, 0, 1) * ((ang > GAP / 2) & (ang < 360 - GAP / 2))

    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * 0.23), fill=(14, 14, 17, 255))
    a = np.asarray(img).astype(float)
    m = ring[..., None]
    a[..., :3] = a[..., :3] * (1 - m) + ring_rgb * m
    out = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(out)
    for deg in (GAP / 2, 360 - GAP / 2):  # round caps on the gap ends, in the stroke's colour there
        th = np.radians(deg - 45)
        px, py = c + R * np.cos(th), c + R * np.sin(th)
        col = tuple(int(v) for v in ring_rgb[int(py), int(px)])
        d.ellipse([px - W / 2, py - W / 2, px + W / 2, py + W / 2], fill=col + (255,))
    dot = N * 0.085
    d.ellipse([c - dot, c - dot, c + dot, c + dot], fill=(236, 236, 241, 255) if on else (120, 120, 128, 255))
    return out


def main():
    sizes = [(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)]
    big = logo(True)
    big.resize((512, 512), Image.LANCZOS).save(UI / "livelens.png")
    big.save(UI / "livelens.ico", sizes=sizes)
    logo(False).save(UI / "livelens_off.ico", sizes=sizes)
    for f in ("livelens.ico", "livelens_off.ico"):  # self-check: every size made it into the file
        assert len(Image.open(UI / f).info["sizes"]) == len(sizes), f
    print("wrote", *(UI / f for f in ("livelens.png", "livelens.ico", "livelens_off.ico")))


if __name__ == "__main__":
    main()
