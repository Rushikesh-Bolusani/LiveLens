"""Draw the LiveLens logo: a magnifying glass whose lens is AI and whose handle is a real turned-wood handle.
Rim: holographic four-colour band (the app's blue, violet, pink, amber) with neon edge lines, a neural-network mesh
of glowing nodes, an outer glow, a few sparks and a faint scanning dot grid in the lens.
Handle: brass ferrule, narrow neck, bead and a swelling wooden grip with a rounded end; layered grain, light and
shadow tinted brown, varnish highlight. Transparent background.
Writes ui/livelens.png, ui/livelens.ico and ui/livelens_off.ico (grey rim and handle, toggle off).
Run: python tools/make_logo.py"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

UI = Path(__file__).resolve().parent.parent / "ui"
N = 1024  # drawn large, downsampled per icon size
STOPS = ["#4F8CFF", "#8B6CFF", "#E25AA8", "#FF9A4D"]  # tokens.css --grad
LIGHT = np.array([-0.5, -0.62, 0.6]) / np.linalg.norm([-0.5, -0.62, 0.6])  # top left, towards the viewer
HALF = (LIGHT + [0, 0, 1]) / np.linalg.norm(LIGHT + [0, 0, 1])


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def ramp(t, stops):
    """Colour at t in [0, 1] along evenly spaced stops (hex strings). t: any array shape."""
    cols = np.stack([rgb(c) for c in stops])
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.clip(x.astype(int), 0, len(stops) - 2)
    f = (x - i)[..., None]
    return cols[i] * (1 - f) + cols[i + 1] * f


def blur(a, r):
    return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))) / 255


def mask(draw_fn):
    """Coverage array from PIL drawing commands."""
    m = Image.new("L", (N, N), 0)
    draw_fn(ImageDraw.Draw(m))
    return np.asarray(m) / 255


def logo(on=True):
    Y, X = np.mgrid[0:N, 0:N] + 0.5
    cx = cy = 0.415 * N
    R, W = 0.262 * N, 0.086 * N  # ring centre-line radius and band width
    dx, dy = X - cx, Y - cy
    d = np.hypot(dx, dy)

    img = np.zeros((N, N, 4))  # premultiplied RGBA on a transparent canvas

    def paint(col, a):
        a = np.clip(a, 0, 1)[..., None]
        img[..., :3] = img[..., :3] * (1 - a) + np.asarray(col, float) * a
        img[..., 3:] = img[..., 3:] * (1 - a) + 255 * a

    grey = (lambda c: np.asarray(c, float).mean(-1, keepdims=True).repeat(3, -1) * 0.85) if not on else (lambda c: c)

    # ---------- handle: a turned wooden handle on the lower-right diagonal
    u = np.array([1, 1]) / np.sqrt(2)
    perp = np.array([-u[1], u[0]])
    p0 = np.array([cx, cy]) + u * (R + W * 0.2)  # starts under the rim
    L = 0.43 * N
    sl = (X - p0[0]) * u[0] + (Y - p0[1]) * u[1]
    side = (X - p0[0]) * perp[0] + (Y - p0[1]) * perp[1]
    z = sl / L  # 0 at the ferrule, 1 at the end

    def profile(z):
        """Handle radius along its length: ferrule, neck with a bead, swelling grip, domed end."""
        r = np.full_like(z, 0.060)
        r = np.where(z < 0.16, 0.064, r)  # brass ferrule
        neck = (z >= 0.16) & (z < 0.30)
        r = np.where(neck, 0.054 + 0.014 * np.exp(-((z - 0.235) / 0.03) ** 2), r)
        grip = z >= 0.30
        r = np.where(grip, 0.058 + 0.026 * np.sin(np.clip((z - 0.30) / 0.62, 0, 1) * np.pi * 0.85), r)
        end = z > 0.9
        r = np.where(end, r * np.sqrt(np.clip(1 - ((z - 0.9) / 0.1) ** 2, 0, 1)), r)
        return r * N

    r = profile(np.clip(z, 0, 1))
    dz = 1e-3
    slope = (profile(np.clip(z + dz, 0, 1)) - profile(np.clip(z - dz, 0, 1))) / (2 * dz * L)  # dr/ds
    h_a = np.clip(r - np.abs(side) + 0.5, 0, 1) * (sl >= 0) * (sl <= L)
    t = np.clip(side / np.maximum(r, 1), -1, 1)
    nz = np.sqrt(1 - t ** 2)
    n_side, n_axis = t, -slope * nz  # round across, tilted along the axis by the profile's slope
    nrm = np.sqrt(n_side ** 2 + n_axis ** 2 + nz ** 2)
    nx = (n_side * perp[0] + n_axis * u[0]) / nrm
    ny = (n_side * perp[1] + n_axis * u[1]) / nrm
    nz = nz / nrm
    diff = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)[..., None]
    spec = np.clip(nx * HALF[0] + ny * HALF[1] + nz * HALF[2], 0, 1)[..., None]

    # soft shadow of handle and rim
    ring_a = np.clip(W / 2 - np.abs(d - R) + 0.5, 0, 1)
    sh = blur(np.maximum(h_a, ring_a), 0.025 * N)
    oy, ox = int(0.022 * N), int(0.016 * N)
    sh = np.pad(sh, ((oy, 0), (ox, 0)))[:N, :N]  # shift down-right without wrapping round the edges
    paint(rgb("#05040A"), sh * 0.6)

    # wood: layered grain that wraps round the turned surface, darker growth lines, pores
    wave = 0.22 * np.sin(z * 6.0) + 0.10 * np.sin(z * 17.0 + 1.1)  # straight-ish grain, gentle drift
    gpos = np.arcsin(t) / (np.pi / 2) * 9.0 + wave
    g1 = 0.5 + 0.5 * np.sin(gpos * np.pi)
    g2 = 0.5 + 0.5 * np.sin(gpos * np.pi * 3.1 + 0.7)
    rng = np.random.default_rng(7)
    pores = blur((rng.random((N, N)) > 0.985).astype(float), 0.6)
    wood = ramp(np.clip(0.25 + 0.5 * z + 0.12 * g1, 0, 1), ["#B07A47", "#94603A", "#7A4B2A", "#5E371D"])
    wood = wood * (1 - 0.20 * (g1 > 0.82)[..., None] - 0.08 * g2[..., None] - 0.25 * pores[..., None])
    lit = wood * (0.42 + 0.78 * diff) + rgb("#3A2114") * 0.15 * (1 - diff)  # shadows tinted brown, not grey
    lit = lit + 255 * 0.42 * spec ** 26  # varnish
    paint(grey(np.clip(lit, 0, 255)), h_a * (z >= 0.16))

    # brass ferrule with two rolled rings
    brass = ramp(np.clip(0.5 + 0.5 * t, 0, 1), ["#E9B949", "#B8862B", "#7A5516"])
    ring_lines = np.exp(-((z - 0.03) / 0.008) ** 2) + np.exp(-((z - 0.135) / 0.008) ** 2)
    b = brass * (0.45 + 0.75 * diff) * (1 - 0.35 * np.clip(ring_lines, 0, 1)[..., None]) + 255 * 0.65 * spec ** 60
    paint(grey(np.clip(b, 0, 255)), h_a * (z < 0.16))

    # ---------- lens: dark glass with a faint scanning dot grid
    lens = np.clip(R - W / 2 - d + 0.5, 0, 1)
    paint(rgb("#0B0A12"), lens)
    step = 0.042 * N
    gx, gy = (X % step) - step / 2, (Y % step) - step / 2
    dots = np.clip(1.5 - np.hypot(gx, gy) / (0.0055 * N), 0, 1)
    fade = np.clip(1 - d / (R - W / 2), 0, 1) ** 0.7
    ang = (np.degrees(np.arctan2(dy, dx)) + 90 + 360) % 360
    base = ramp(ang / 360, STOPS + STOPS[:1])
    paint(grey(base), lens * dots * fade * 0.55)

    # ---------- rim: holographic band
    shimmer = np.clip((np.sin(np.radians(ang) * 7 + (d - R) / (0.02 * N)) - 0.1) * 3, 0, 1)  # crisp iridescent facets
    holo = np.clip(base * (0.70 + 0.30 * shimmer[..., None]), 0, 255)
    # shade the band as a torus: its tube normal points outward across the band and towards the viewer
    across = np.clip((d - R) / (W / 2), -1, 1)
    tz = np.sqrt(1 - across ** 2)
    rdx, rdy = dx / np.maximum(d, 1), dy / np.maximum(d, 1)
    tdiff = np.clip(across * (rdx * LIGHT[0] + rdy * LIGHT[1]) + tz * LIGHT[2], 0, 1)[..., None]
    holo = np.clip(holo * (0.40 + 0.85 * tdiff), 0, 255)
    paint(rgb("#000000"), np.clip(R - W / 2 - d + 0.5, 0, 1) * np.exp(-(R - W / 2 - d) / (0.025 * N)) * 0.6)  # rim's shadow on the glass
    if on:
        paint(base, blur(ring_a, 0.024 * N) * 0.22 * (1 - ring_a))  # tight outer glow
    paint(grey(holo), ring_a)
    for rr_ in (R - W / 2 + 0.010 * N, R + W / 2 - 0.010 * N):  # neon edge lines
        line = np.clip(0.0055 * N - np.abs(d - rr_) + 0.5, 0, 1)
        paint(grey(np.clip(base * 0.6 + 80, 0, 255)), line * 0.35)

    # neural mesh inside the band: nodes at two radii, linked to their neighbours
    k = 14
    nodes = []
    for j in range(k):
        aj = j * 360 / k + (8 if j % 2 else -4)
        rj = R + (0.022 if j % 2 else -0.020) * N
        nodes.append((cx + rj * np.sin(np.radians(aj)), cy - rj * np.cos(np.radians(aj))))
    links = [(j, (j + 1) % k) for j in range(k)] + [(j, (j + 2) % k) for j in range(0, k, 2)]
    lw = max(2, int(0.0065 * N))
    mesh = mask(lambda dr: [dr.line([nodes[a_], nodes[b_]], fill=255, width=lw) for a_, b_ in links])
    paint(grey(np.full(3, 235.0)), mesh * ring_a * 0.5)
    halo = mask(lambda dr: [dr.ellipse([x - 0.022 * N, y - 0.022 * N, x + 0.022 * N, y + 0.022 * N], fill=255)
                            for x, y in nodes])
    if on:
        paint(np.full(3, 255.0), blur(halo, 0.006 * N) * 0.25)
    core = mask(lambda dr: [dr.ellipse([x - 0.010 * N, y - 0.010 * N, x + 0.010 * N, y + 0.010 * N], fill=255)
                            for x, y in nodes])
    paint(np.full(3, 255.0) if on else np.full(3, 170.0), core)

    if on:  # a few sparks around the rim
        pts = [(cx + (R + o * N) * np.sin(np.radians(a_)), cy - (R + o * N) * np.cos(np.radians(a_)))
               for a_, o in [(32, 0.068), (118, 0.074), (232, 0.070), (300, 0.078)]]
        spark = mask(lambda dr: [dr.ellipse([x - 0.006 * N, y - 0.006 * N, x + 0.006 * N, y + 0.006 * N], fill=255)
                                 for x, y in pts])
        paint(np.full(3, 255.0), np.maximum(spark, blur(spark, 0.005 * N) * 0.7))

    al = img[..., 3:] / 255
    img[..., :3] = np.where(al > 0, img[..., :3] / np.maximum(al, 1e-6), 0)  # un-premultiply
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA")


def tight(im):
    """Crop to the glass itself (drop the faint glow and shadow margin), square, so it fills small icons like the tray."""
    x0, y0, x1, y1 = im.getchannel("A").point(lambda v: 255 if v > 90 else 0).getbbox()
    side = max(x1 - x0, y1 - y0) + 8
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im.crop((x0, y0, x1, y1)), ((side - (x1 - x0)) // 2, (side - (y1 - y0)) // 2))
    return sq


def main():
    sizes = [(s, s) for s in (16, 20, 24, 32, 40, 48, 64, 128, 256)]
    big = logo(True)
    big.resize((512, 512), Image.LANCZOS).save(UI / "livelens.png")
    tight(big).save(UI / "livelens.ico", sizes=sizes)
    tight(logo(False)).save(UI / "livelens_off.ico", sizes=sizes)
    for f in ("livelens.ico", "livelens_off.ico"):  # self-check: every size made it into the file
        assert len(Image.open(UI / f).info["sizes"]) == len(sizes), f
    print("wrote", *(UI / f for f in ("livelens.png", "livelens.ico", "livelens_off.ico")))


if __name__ == "__main__":
    main()
