"""Draw the LiveLens logo: a realistic magnifying glass. Gradient rim (the app's blue-violet-pink-amber) with bevel
lighting, tinted glass with reflections, glossy dark handle with a metal collar, soft drop shadow.
Writes ui/livelens.png, ui/livelens.ico and ui/livelens_off.ico (grey rim, toggle off).
Run: python tools/make_logo.py"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

UI = Path(__file__).resolve().parent.parent / "ui"
N = 1024  # drawn large, downsampled per icon size
STOPS = ["#4F8CFF", "#8B6CFF", "#E25AA8", "#FF9A4D"]  # tokens.css --grad
LIGHT = np.array([-0.45, -0.6, 0.66]) / np.linalg.norm([-0.45, -0.6, 0.66])  # from the top left, towards the viewer
HALF = (LIGHT + [0, 0, 1]) / np.linalg.norm(LIGHT + [0, 0, 1])  # Blinn half vector


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def shade(base, nx, ny, nz, amb=0.32, diff=0.78, spec=0.9, shine=40):
    """Lambert + Blinn-Phong on a per-pixel normal. base: (...,3) colour 0-255."""
    d = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)[..., None]
    s = np.clip(nx * HALF[0] + ny * HALF[1] + nz * HALF[2], 0, 1)[..., None] ** shine
    return np.clip(base * (amb + diff * d) + 255 * spec * s, 0, 255)


def over(dst, rgb_, a):
    """Alpha-composite colour rgb_ with coverage a onto dst (H,W,4 float, premultiplied-free)."""
    a = np.clip(a, 0, 1)[..., None]
    out_a = a + dst[..., 3:] * (1 - a)
    dst[..., :3] = np.where(out_a > 0, (rgb_ * a + dst[..., :3] * dst[..., 3:] * (1 - a)) / np.maximum(out_a, 1e-6), 0)
    dst[..., 3:] = out_a


def logo(on=True):
    Y, X = np.mgrid[0:N, 0:N] + 0.5
    cx = cy = 0.42 * N
    ri, ro = 0.232 * N, 0.318 * N  # rim inner / outer radius
    dx, dy = X - cx, Y - cy
    d = np.hypot(dx, dy) + 1e-6
    img = np.zeros((N, N, 4))

    # handle: capsule from the rim towards the lower right, a cylinder lit across its width
    u = np.array([1, 1]) / np.sqrt(2)
    p0 = np.array([cx, cy]) + u * (ro - 0.02 * N)
    p1 = np.array([0.885 * N, 0.885 * N])
    L = np.linalg.norm(p1 - p0)
    s = np.clip((X - p0[0]) * u[0] + (Y - p0[1]) * u[1], 0, L)
    qx, qy = X - (p0[0] + s * u[0]), Y - (p0[1] + s * u[1])
    q = np.hypot(qx, qy)
    side = np.sign(qx * -u[1] + qy * u[0])  # which side of the axis
    hw = 0.062 * N
    t = np.clip(side * q / hw, -1, 1)
    perp = np.array([-u[1], u[0]])
    nx, ny, nz = t * perp[0], t * perp[1], np.sqrt(1 - t ** 2)
    handle_a = np.clip(hw - q + 0.5, 0, 1)

    # rim coverage (needed for the shadow before drawing)
    mid, half = (ri + ro) / 2, (ro - ri) / 2
    rim_a = np.clip(half - np.abs(d - mid) + 0.5, 0, 1)
    glass_a = np.clip(ri - d + 0.5, 0, 1)

    # soft drop shadow of the whole glass
    sh = np.maximum.reduce([rim_a, glass_a * 0.6, handle_a])
    sh_img = Image.fromarray((sh * 255).astype(np.uint8)).transform(
        (N, N), Image.AFFINE, (1, 0, -0.03 * N, 0, 1, -0.04 * N)).filter(ImageFilter.GaussianBlur(0.03 * N))
    over(img, np.zeros(3), np.asarray(sh_img) / 255 * 0.45)

    # handle body: glossy near-black, slightly lighter towards the end cap
    hb = rgb("#24242C") + (s / L)[..., None] * 8
    over(img, shade(hb, nx, ny, nz, amb=0.55, diff=0.9, spec=0.55, shine=28), handle_a)
    # metal collar where the handle meets the rim
    col_len = 0.085 * N
    col_a = np.clip(hw * 1.18 - q + 0.5, 0, 1) * np.clip(col_len - s + 0.5, 0, 1) * (s > 0)
    tc = np.clip(side * q / (hw * 1.18), -1, 1)
    over(img, shade(rgb("#B8BCC8"), tc * perp[0], tc * perp[1], np.sqrt(1 - tc ** 2), amb=0.45, spec=1.0, shine=60),
         col_a)
    ring_line = np.clip(1.2 - np.abs(s - col_len * 0.55), 0, 1) * col_a  # a groove on the collar
    over(img, rgb("#5A5E6A"), ring_line * 0.8)

    # glass: faint cool tint, denser towards the edge, darker inner shadow under the rim
    e = (d / ri) ** 3
    tint = rgb("#C8DCFF") * (1 - 0.35 * e)[..., None]
    over(img, tint, glass_a * (0.16 + 0.22 * e))
    inner = np.clip(1 - (ri - d) / (0.05 * N), 0, 1) * glass_a  # shadow cast by the rim onto the glass
    over(img, rgb("#0E0E11"), inner * 0.35 * np.clip(0.5 - (dx + dy) / (2.8 * ri), 0, 1))

    # rim: brand gradient around the ring, lit as a rounded tube (bevel)
    ring = STOPS + STOPS[:1]  # full sweep blue -> violet -> pink -> amber -> back to blue: every colour, no seam
    ang = (np.degrees(np.arctan2(dy, dx)) + 90 + 360) % 360  # blue at the top
    tt = ang / 360 * (len(ring) - 1)
    i = np.clip(tt.astype(int), 0, len(ring) - 2)
    f = (tt - i)[..., None]
    cols = np.stack([rgb(c) for c in ring])
    base = cols[i] * (1 - f) + cols[i + 1] * f
    if not on:
        base = base.mean(-1, keepdims=True).repeat(3, -1) * 0.8
    tr = np.clip((d - mid) / half, -1, 1)
    over(img, shade(base, tr * dx / d, tr * dy / d, np.sqrt(1 - tr ** 2), amb=0.78, diff=0.32, spec=0.55, shine=70),
         rim_a)  # light shading: keep the colours saturated

    # reflections on the glass: a soft window highlight top-left, a thin arc lower-right, a small glint
    a = np.radians(-35)
    rx, ry = dx + 0.36 * ri, dy + 0.40 * ri
    ex, ey = rx * np.cos(a) - ry * np.sin(a), rx * np.sin(a) + ry * np.cos(a)
    hl = np.exp(-((ex / (0.50 * ri)) ** 2 + (ey / (0.22 * ri)) ** 2) * 2.2)
    over(img, np.full(3, 255.0), hl * glass_a * 0.62)
    arc = np.clip(1 - np.abs(d - 0.86 * ri) / (0.025 * N), 0, 1) * np.clip((dx + dy) / (1.2 * ri) - 0.35, 0, 1)
    over(img, np.full(3, 255.0), arc * glass_a * 0.30)
    g = np.exp(-(((dx + 0.05 * ri) ** 2 + (dy + 0.62 * ri) ** 2) / (0.055 * ri) ** 2))
    over(img, np.full(3, 255.0), g * glass_a * 0.85)

    return Image.fromarray(np.dstack([img[..., :3], img[..., 3:] * 255]).astype(np.uint8), "RGBA")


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
