"""Draw the LiveLens logo: a magnifying glass where the lens is AI and the handle is natural wood. The rim sweeps
through the app's four colours with circuit traces, glowing nodes and a soft glow; the handle is brown wood with
grain. Flat style on a dark rounded tile.
Writes ui/livelens.png, ui/livelens.ico and ui/livelens_off.ico (grey, toggle off).
Run: python tools/make_logo.py"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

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

    # handle: brown wooden capsule towards the lower right
    u = np.array([1, 1]) / np.sqrt(2)
    p0 = np.array([cx, cy]) + u * (R + W * 0.3)
    p1 = np.array([0.835 * N, 0.835 * N])
    L = np.linalg.norm(p1 - p0)
    hw = 0.082 * N
    sl = (X - p0[0]) * u[0] + (Y - p0[1]) * u[1]  # along the handle
    s = np.clip(sl, 0, L)
    side = (X - p0[0]) * -u[1] + (Y - p0[1]) * u[0]  # across it
    q = np.hypot(X - (p0[0] + s * u[0]), Y - (p0[1] + s * u[1]))
    hmask = hw - q + 0.5
    # wood: warm brown, grain running along the handle with gentle waves and a couple of darker streaks
    t = side / hw  # -1..1 across the handle
    wave = 0.018 * N * np.sin(sl / (0.11 * N)) + 0.008 * N * np.sin(sl / (0.037 * N) + 1.3)
    g = np.sin((side + wave) / (0.0105 * N)) * 0.5 + 0.5
    grain = np.clip((g - 0.62) * 3.2, 0, 1)
    streak = np.exp(-(((side + wave * 0.6) - 0.32 * hw) / (0.05 * hw)) ** 2) + \
        np.exp(-(((side - wave * 0.5) + 0.45 * hw) / (0.035 * hw)) ** 2)
    skin = ramp(s / L, ["#A9713F", "#8E5A2E", "#7A4A24"])
    skin = skin * (1 - 0.22 * grain[..., None] - 0.18 * np.clip(streak, 0, 1)[..., None])
    skin = skin * (0.9 + 0.16 * np.sqrt(np.clip(1 - t ** 2, 0, 1)))[..., None]  # rounded: lighter down the middle
    paint(skin if on else grey(skin), hmask)

    # rim (AI): soft glow, then every colour once around the ring, closing back to blue so there is no seam
    ang = (np.degrees(np.arctan2(dy, dx)) + 90 + 360) % 360  # blue at the top, clockwise
    rcol = rcol0 = ramp(ang / 360, STOPS + STOPS[:1])
    if not on:
        rcol = grey(rcol0)
    ring_a = np.clip(W / 2 - np.abs(d - R) + 0.5, 0, 1)
    if on:
        glow = np.asarray(Image.fromarray((ring_a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.035 * N)))
        paint(rcol, glow / 255 * 0.55 * (1 - ring_a))
    paint(rcol, ring_a)

    # circuit on the ring: arc traces between nodes, short spurs, nodes with a bright core
    over = Image.new("L", (N, N), 0)
    dr = ImageDraw.Draw(over)
    lw = int(0.014 * N)
    nodes = [(a, R + o) for a, o in ((20, 0.022 * N), (75, -0.022 * N), (150, 0.022 * N), (205, -0.022 * N),
                                     (260, 0.022 * N), (320, -0.022 * N))]
    pt = lambda a, r: (cx + r * np.sin(np.radians(a)), cy - r * np.cos(np.radians(a)))  # angle from the top, clockwise
    for (a, r) in nodes:
        span = 38
        box = [cx - r, cy - r, cx + r, cy + r]
        dr.arc(box, a - 90 + 6, a - 90 + span, fill=255, width=lw)  # trace leaving the node along the ring
        x0, y0 = pt(a, r)
        x1, y1 = pt(a, r + (0.04 * N if r < R else -0.04 * N))
        dr.line([x0, y0, x1, y1], fill=255, width=lw)  # spur across the ring
    trace = np.asarray(over) / 255 * ring_a
    paint(np.array(rgb("#0E0E11")) if on else np.full(3, 30.0), trace * 0.78)
    core = Image.new("L", (N, N), 0)
    dc = ImageDraw.Draw(core)
    for (a, r) in nodes:
        x0, y0 = pt(a, r)
        k = 0.026 * N
        dc.ellipse([x0 - k, y0 - k, x0 + k, y0 + k], fill=255)
    core_a = np.asarray(core) / 255
    paint(np.array(rgb("#0E0E11")), core_a * 0.85)
    dot = Image.new("L", (N, N), 0)
    dd = ImageDraw.Draw(dot)
    for (a, r) in nodes:
        x0, y0 = pt(a, r)
        k = 0.012 * N
        dd.ellipse([x0 - k, y0 - k, x0 + k, y0 + k], fill=255)
    paint(np.full(3, 250.0) if on else np.full(3, 150.0), np.asarray(dot) / 255)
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
