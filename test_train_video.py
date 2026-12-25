import cv2
import numpy as np
import pytest
from PIL import Image

import frame_ssl
from tools import train_video as tv


def test_import_does_not_load_clip():
    assert frame_ssl._enc is None


def test_per_video_mean_and_labels():
    vid = np.array(["a", "a", "b", "b", "b", "c"])
    s = np.array([0.2, 0.4, 0.9, 0.7, 0.8, 0.1])
    y = np.array([0, 0, 1, 1, 1, 0])
    mask = np.array([True, True, True, True, True, False])
    lab, score = tv.per_video(mask, s, vid, y)
    assert lab.tolist() == [0, 1]  # sorted keys a, b; c masked out
    np.testing.assert_allclose(score, [0.3, 0.8])


@pytest.fixture
def mp4(tmp_path):
    p = str(tmp_path / "clip.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    if not w.isOpened():
        pytest.skip("cv2 cannot write mp4v here")
    for i in range(40):
        w.write(np.full((48, 64, 3), i * 6, np.uint8))
    w.release()
    return p


def _check(imgs, n):
    assert len(imgs) == n
    assert all(isinstance(im, Image.Image) and im.mode == "RGB" and im.size == (64, 48) for im in imgs)


def test_frames(mp4):
    _check(tv.frames(mp4), tv.FRAMES)
    _check(tv.frames(mp4, n=8), 8)


def test_early_frames(mp4):
    _check(tv.early_frames(mp4, step=10), tv.FRAMES)  # frames 0, 10, 20, 30
    _check(tv.early_frames(mp4), 3)  # step 15 on a 40-frame clip: 0, 15, 30, then the video ends
    first = np.asarray(tv.early_frames(mp4, n=1)[0])
    assert first.mean() < 10  # frame 0 is the darkest: read in order from the start


def test_unseen_families():
    assert tv.unseen("phys-kling-3.0") and tv.unseen("aigvd-Sora") and tv.unseen("veo31")
    assert not tv.unseen("ray2") and not tv.unseen("real-cartoon")


def test_player_like_is_16_9_screen_image():
    import random

    im = tv.player_like(Image.new("RGB", (300, 300), (200, 30, 30)), random.Random(0))
    assert im.mode == "RGB" and abs(im.size[0] / im.size[1] - 16 / 9) < 0.05
    assert np.asarray(im)[:, :5].mean() < 40  # letterboxed: black side bars


def _rows(**cols):
    return {k: np.array(v) for k, v in cols.items()}


def test_balance_views_evens_player_look_per_source_and_overall():
    # source s: 2 real + 6 AI player rows; source t: 4 AI player rows only; 3 screen rows untouched
    a = _rows(y=[0, 0] + [1] * 6 + [1] * 4 + [0, 1, 1], subset=["s"] * 8 + ["t"] * 4 + ["s"] * 3,
              view=["player"] * 12 + ["screen"] * 3)
    ix = tv.balance_views(np.arange(15), a)
    pv = ix[a["view"][ix] == "player"]
    assert (a["y"][pv] == 0).sum() == (a["y"][pv] == 1).sum() == 2  # s: 2 v 2, then overall 2 real v 2 of 6 AI
    assert set(range(12, 15)) <= set(ix.tolist())


def test_app_path_scores_frames_like_the_app():
    # clip a: frames (mean of the two app views) 0.9, 0.8, 0.7 -> clear AI after 3 (settle hi 0.7); clip b: never clear
    a = _rows(vid=["a"] * 8 + ["b"] * 4, y=[1] * 8 + [0] * 4, k=[0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3],
              view=["player", "player2"] * 4 + ["player"] * 4)
    s = np.array([0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.0, 0.0, 0.5, 0.5, 0.5, 0.6])
    lab, p = tv.app_path(s, a, np.ones(12, bool))
    assert lab.tolist() == [1, 0]
    np.testing.assert_allclose(p, [0.8, 0.525])  # a stops at frame 3 (frame 4's 0.0 never seen); b: mean of all 4
