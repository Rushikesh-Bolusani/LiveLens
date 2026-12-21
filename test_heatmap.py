import numpy as np
from PIL import Image
import heatmap as H


def redness(im):
    a = np.asarray(im, float)
    return float((a[..., 0] - a[..., 1:].mean(-1)).mean() / 255)


def test_grid_shape_and_hot_patch_found():
    img = Image.new("RGB", (448, 448), "white")
    img.paste((255, 0, 0), (224, 224, 448, 448))  # bottom-right quarter is "AI"
    grid = H.patch_scores(img, redness)  # fake detector: P(AI) = how red the patch is
    assert grid.shape == (3, 3)  # windows at 0, 112, 224 per axis
    assert np.unravel_index(grid.argmax(), grid.shape) == (2, 2) and grid[0, 0] == 0


def test_small_image_scored_whole_and_overlay_keeps_size():
    img = Image.new("RGB", (100, 80), "gray")
    grid = H.patch_scores(img, lambda p: 0.7)
    assert grid.shape == (1, 1)
    out = H.overlay(img, grid)
    assert out.size == img.size and np.asarray(out)[..., 0].mean() > np.asarray(img)[..., 0].mean()
