import pytest
from livelens import Monitor

def mk(mode="image", scores=(0.9,), grab=lambda r: "img"):
    it = iter(scores)
    return Monitor(mode, {"left": 0, "top": 0, "width": 50, "height": 50}, grab, {mode: lambda img: next(it)})

def test_flags_ai_and_summarises():
    m = mk(scores=(0.9, 0.9, 0.9))
    assert [m.step()[1] for _ in range(3)] == ["Likely AI"] * 3
    assert "3 flagged" in m.summary() and "first at" in m.summary()

def test_uncertain_band_and_smoothing():
    m = mk(scores=(0.9, 0.1, 0.5))
    m.step(); m.step()
    p, v = m.step()
    assert abs(p - 0.5) < 1e-9 and v == "Uncertain"  # mean of 0.9, 0.1, 0.5

def test_short_text_is_not_judged():
    m = mk("text", scores=(None,))
    assert m.step()[0] is None and m.summary() == "No scores yet."

def test_unknown_mode_refused():
    with pytest.raises(ValueError): mk("smell")

def test_real_scoring_math_on_fake_model():
    from scoring import ai_prob, score_text
    fake = lambda t, **k: [[{"label": "ChatGPT", "score": 0.8}, {"label": "Human", "score": 0.2}]]
    assert score_text("word " * 50, det=fake) == 0.8
    assert score_text("too short", det=fake) is None
    assert ai_prob([{"label": "fake", "score": 0.3}, {"label": "real", "score": 0.7}]) == 0.3


def test_black_region_is_never_scored():
    from PIL import Image
    m = mk(scores=(0.9,), grab=lambda r: Image.new("RGB", (40, 40)))
    p, text = m.step()
    assert p is None and "protected" in text and m.summary() == "No scores yet."
    m = Monitor("video", {"left": 0}, lambda r: {"frame": Image.new("RGB", (9, 9)), "audio": (None, 16000)}, {"video": lambda b: 0.9})
    assert m.step()[0] is None


def test_mode_specific_reasons_and_fusion_note():
    assert "Too short" in mk("text", scores=(None,)).step()[1]
    assert "No audio" in Monitor("voice", None, lambda r: (None, 16000), {"voice": lambda c: None}).step()[1]
    m = Monitor("video", {"left": 0}, lambda r: {"frame": "f"}, {"video": lambda b: (0.9, "video only (no audio)")})
    assert m.step() == (0.9, "Likely AI, video only (no audio)")


def test_spectrogram_shows_tone_at_right_height_and_monitor_keeps_last_audio():
    import numpy as np
    from livelens import spectrogram
    sr = 16000
    x = np.sin(2 * np.pi * 2000 * np.arange(sr) / sr).astype("float32")  # 2 kHz = 1/4 of the 0-8 kHz range
    a = np.asarray(spectrogram(x, sr, size=(100, 80)), float)
    row = a.mean(1).argmax()
    assert abs(row - 80 * 3 / 4) <= 3  # flipped: 2 kHz sits a quarter of the way up from the bottom
    m = Monitor("voice", None, lambda r: (x, sr), {"voice": lambda c: 0.5})
    m.step()
    assert m.last_audio[1] == sr


def test_unvalidated_voice_never_gives_a_verdict(monkeypatch):
    import numpy as np

    import livelens
    monkeypatch.setitem(livelens.UNVALIDATED, "voice", "No verdict: test")
    clip = (np.ones(16000, "float32") * 0.1, 16000)
    m = Monitor("voice", None, lambda r: clip, {"voice": lambda c: 0.99})
    p, text = m.step()
    assert p == 0.99 and text.startswith("Uncertain, no verdict") and "Likely" not in text
    assert "0 flagged" in m.summary()


def test_video_verdict_ignores_unvalidated_voice():
    from livelens import video_frame_only
    p, note = video_frame_only(0.1, 0.99)  # real-looking frame, voice model shouting "AI"
    assert p == 0.1 and "99%" in note and "not counted" in note
    assert video_frame_only(0.7, None) == (0.7, "frame only (no audio)")
    assert video_frame_only(None, 0.99)[0] is None
