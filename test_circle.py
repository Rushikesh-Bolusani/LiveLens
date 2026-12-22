import re
from pathlib import Path

import circle as C
from app import data_url, pill_place
from PIL import Image

UI = Path(__file__).parent / "ui"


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


def test_select_box_tap_vs_circle():
    assert C.select_box([(500, 400), (503, 402)], (1920, 1080)) == C.tap_box(500, 400, (1920, 1080))
    assert C.select_box([(100, 100), (300, 100), (300, 300), (100, 300)], (1920, 1080)) == (88, 88, 312, 312)
    assert C.select_box([(100, 100), (100, 120)], (1920, 1080)) is None  # a short line circles nothing


def test_auto_mode_and_chip_order():
    assert C.auto_mode("word " * 60) == "text" and C.auto_mode("Sale 50% off") == "image"
    assert C.MODES == ["auto", "text", "image", "video", "voice"]
    chips = re.findall(r'class="chip" data-m="(\w+)">(\w+)<', (UI / "overlay.html").read_text(encoding="utf-8"))
    assert chips == [("auto", "Auto"), ("text", "Text"), ("image", "Image"), ("video", "Video"), ("voice", "Audio")]


def test_parse_result():
    r = C.parse_result(0.873, "Likely AI, video only (no audio)", used="video")
    assert r == {"p": 0.873, "verdict": "Likely AI", "title": "Likely AI",
                 "detail": "Checked as video. Video only (no audio).", "used": "video"}
    assert C.parse_result(0.1, "Likely human")["detail"] == ""
    blank = C.parse_result(None, "Screen looks black (protected video?)")
    assert blank["p"] is None and blank["verdict"] is None and "black" in blank["detail"]


def test_data_url_and_pages_exist():
    url = data_url(Image.new("RGB", (4, 4), (255, 0, 0)))
    assert url.startswith("data:image/jpeg;base64,") and len(url) > 40
    for page in ("overlay.html", "pill.html", "launcher.html", "tokens.css"):
        assert (UI / page).exists()
    assert "estimate, not proof" in (UI / "pill.html").read_text(encoding="utf-8").lower()
    overlay = (UI / "overlay.html").read_text(encoding="utf-8")
    assert "not proof" in overlay
    assert 'id="hear"' in overlay and "function listen(" in overlay and 'id="heard"' in overlay  # audio needs no circle


def test_live_pill_avoids_the_watched_region():
    screen, size = (1920, 1080), (440, 132)
    x, y = pill_place(None, screen, size)
    assert (x, y) == (740, 1080 - 132 - 90)
    covered = {"left": 600, "top": 700, "width": 700, "height": 300}  # region where the pill would go
    assert pill_place(covered, screen, size)[1] == 24


def test_verbs_match_the_medium():
    assert C.live_verb("voice") == "Listening" and C.live_button("voice") == "Listen live"
    assert C.live_verb("video") == "Watching & listening" and C.live_button("video") == "Watch & listen live"
    assert C.live_verb("image") == C.live_verb("text") == "Watching" and C.live_button("text") == "Watch live"
    page = (UI / "overlay.html").read_text(encoding="utf-8")
    for mode in ("voice", "video"):  # the page's button text must agree with the Python helper
        assert f'{mode}: "{C.live_button(mode)}"' in page
