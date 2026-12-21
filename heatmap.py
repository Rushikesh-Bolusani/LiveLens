"""Patch heatmap for images (plan L7): score ~224 px windows with 50% overlap, overlay a smoothed red map.
Qualitative only: no dataset here has edit masks to check it against."""
import numpy as np
from PIL import Image


def patch_scores(img, score, win=224, stride=112):
    """Returns (grid of P(AI) per window, boxes). Images smaller than one window are scored whole (1x1 grid)."""
    w, h = img.size
    xs = list(range(0, max(w - win, 0) + 1, stride)) or [0]
    ys = list(range(0, max(h - win, 0) + 1, stride)) or [0]
    grid = np.zeros((len(ys), len(xs)))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            grid[i, j] = score(img.crop((x, y, min(x + win, w), min(y + win, h))))
    return grid


def overlay(img, grid, alpha=0.45):
    """Red where P(AI) is high, transparent where low; bilinear upsampling smooths the patch grid."""
    heat = Image.fromarray((np.clip(grid, 0, 1) * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    red = Image.new("RGB", img.size, (255, 0, 0))
    mask = heat.point(lambda v: int(v * alpha))
    return Image.composite(red, img.convert("RGB"), mask)
