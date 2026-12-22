import random

from PIL import Image

import image_ssl as S
from tools.train_image import group_of, take


def test_views_are_rgb_and_downscaled():
    v = S.views(Image.new("RGBA", (2000, 1000), (10, 200, 30, 255)), random.Random(0))
    assert set(v) == {"orig", "matched", "screen"}
    assert v["orig"].size == (2000, 1000) and v["matched"].size == (512, 256)
    assert max(v["screen"].size) in (480, 720, 1024) and all(i.mode == "RGB" for i in v.values())


def test_group_of_is_stable_and_case_insensitive():
    assert group_of("A cat ", 1) == group_of("a cat", 2)
    assert group_of(None, 1) != group_of(None, 2)  # no prompt: each row is its own group


def test_take_balances_classes_and_caps_ai_generators_only():
    cnt, per_gen = {0: 0, 1: 0}, {}
    rows = [{"label": "real", "model": "laion"}] * 5 + [{"label": "fake", "model": "sd"}] * 5 + [{"label": "fake", "model": "mj"}]
    kept = [take(r, cnt, per_gen, n_real=4, n_ai=3, cap=2) for r in rows]
    assert kept == [True] * 4 + [False] + [True, True, False, False, False, True]
    assert cnt == {0: 4, 1: 3} and per_gen == {"laion": 4, "sd": 2, "mj": 1}


def test_screen_view_is_reproducible_from_its_seed():
    img = Image.new("RGB", (1500, 900), (120, 60, 30))
    a, b = S.views(img, random.Random("x.img")), S.views(img, random.Random("x.img"))
    assert a["screen"].size == b["screen"].size and a["screen"].tobytes() == b["screen"].tobytes()
