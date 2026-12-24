"""Draw the LiveLens logo: a flat magnifying glass on a dark rounded tile. The rim sweeps through the app's four
colours (blue, violet, pink, amber) at full saturation; the handle runs pink to amber.
Writes ui/livelens.png, ui/livelens.ico and ui/livelens_off.ico (grey, toggle off).
Run: python tools/make_logo.py"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

UI = Path(__file__).resolve().parent.parent / "ui"
N = 1024  # drawn large, downsampled per icon size
STOPS = ["#4F8CFF", "#8B6CFF", "#E25AA8", "#FF9A4D"]  # tokens.css --grad


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def ramp(t, stops):
    """Colour at t in [0, 1] along evenly spaced stops. t: any array shape."""
    cols = np.stack([rgb(c) for c in stops])
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.clip(x.astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    return cols[i] * (1 - f) + cols[i + 1] * f


def logo(on=True):
    Y, X = np.mgrid[0:N, 0:N] + 0.5
    cx = cy = 0.43 * N
    R, W = 0.255 * N, 0.105 * N  # ring centre-line radius and stroke width
    dx, dy = X - cx, Y - cy
    d = np.hypot(dx, dy)

    tile = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(tile).rounded_rectangle([0, 0, N - 1, N - 1], radius=int(N * 0.23), fill=(14, 14, 17, 255))
    img = np.asarray(tile).astype(float)

    def paint(col, a):
        a = np.clip(a, 0, 1)[..., None]
        img[..., :3] = img[..., :3] * (1 - a) + col * a

    grey = lambda c: c.mean(-1, keepdims=True).repeat(3, -1) * 0.8

    # handle: rounded capsule from the ring towards the lower right, pink -> amber along its length
    u = np.array([1, 1]) / np.sqrt(2)
    p0 = np.array([cx, cy]) + u * (R + W * 0.3)
    p1 = np.array([0.835 * N, 0.835 * N])
    L = np.linalg.norm(p1 - p0)
    s = np.clip((X - p0[0]) * u[0] + (Y - p0[1]) * u[1], 0, L)
    q = np.hypot(X - (p0[0] + s * u[0]), Y - (p0[1] + s * u[1]))
    hcol = ramp(s / L, STOPS[2:])
    paint(hcol if on else grey(hcol), 0.075 * N - q + 0.5)

    # rim: every colour once around the ring, closing back to blue so there is no seam
    ang = (np.degrees(np.arctan2(dy, dx)) + 90 + 360) % 360  # blue at the top, clockwise
    rcol = ramp(ang / 360, STOPS + STOPS[:1])
    paint(rcol if on else grey(rcol), W / 2 - np.abs(d - R) + 0.5)
    return Image.fromarray(img.astype(np.uint8), "RGBA")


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
