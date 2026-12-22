import numpy as np
from PIL import Image
import circle as C
from app import pill_place


def test_stroke_box():
    loop = [(100, 100), (300, 90), (320, 250), (110, 260), (95, 120)]
    assert C.stroke_box(loop, pad=10) == (85, 80, 330, 270)
    assert C.stroke_box([(5, 5), (400, 300)], pad=10, size=(200, 150)) == (0, 0, 200, 150)  # clamped to the screen
    assert C.stroke_box([(50, 50), (55, 52)]) is None  # a tap is not a circle


def test_tap_box_stays_on_screen():
    assert C.tap_box(500, 400, (1920, 1080)) == (340, 240, 660, 560)
    assert C.tap_box(5, 1075, (1920, 1080)) == (0, 760, 320, 1080)  # corner tap pushed inside
    l, t, r, b = C.tap_box(50, 50, (200, 150))  # tiny screen: box shrinks to fit
    assert (l, t) == (0, 0) and r <= 200 and b <= 150


def test_compose_dims_outside_and_keeps_selection_bright():
    shot = Image.new("RGB", (200, 100), (200, 200, 200))
    out = np.asarray(C.compose(shot, (50, 20, 150, 80), dim=0.5, radius=10))
    assert out[50, 100, 0] == 200 and out[5, 5, 0] == 100  # inside bright, outside dimmed
    assert out[20, 50, 0] == 100  # rounded corner: the very corner pixel stays dimmed
    heat = Image.new("RGB", (10, 10), (255, 0, 0))
    assert tuple(np.asarray(C.compose(shot, (50, 20, 150, 80), inner=heat))[50, 100]) == (255, 0, 0)


def test_edge_glow_tints_edges_only():
    img = Image.new("RGB", (300, 200), (0, 0, 0))
    a = np.asarray(C.edge_glow(img, width=10))
    assert a[0, 150].sum() > 200 and a[199, 150].sum() > 200 and a[100, 0].sum() > 200  # edges glow
    assert a[100, 150].sum() == 0  # centre untouched


def test_auto_mode_and_sheet_shift():
    assert C.auto_mode("word " * 60) == "text" and C.auto_mode("Sale 50% off") == "image"
    assert C.sheet_shift((0, 100, 50, 300), 1000) == 0  # selection is above the sheet
    assert C.sheet_shift((0, 700, 50, 950), 1000, sheet_h=250) == 950 + 24 - 750  # scroll up so it stays visible
    assert C.sheet_shift(None, 1000) == 0


def test_live_pill_avoids_the_watched_region():
    screen, size = (1920, 1080), (440, 132)
    x, y = pill_place(None, screen, size)
    assert (x, y) == (740, 1080 - 132 - 90)
    covered = {"left": 600, "top": 700, "width": 700, "height": 300}  # region where the pill would go
    assert pill_place(covered, screen, size)[1] == 24


def test_pill_is_rounded_and_gradient():
    img = np.asarray(C.pill(100, 40, "#000000", grad=["#ff0000", "#0000ff"]))
    assert img.shape == (40, 100, 3)
    assert img[0, 0].sum() == 0  # corner outside the rounding stays background
    assert img[20, 5, 0] > img[20, 5, 2] and img[20, 94, 2] > img[20, 94, 0]  # red on the left, blue on the right
    ringed = np.asarray(C.pill(100, 40, "#000000", fill="#202020", ring=["#ffffff"] * 2))
    assert ringed[20, 0].sum() > 600 and tuple(ringed[20, 50]) == (32, 32, 32)  # bright border, solid inside
    assert [n for _, n in C.CHIPS] == ["Auto", "Text", "Image", "Video", "Audio"]
