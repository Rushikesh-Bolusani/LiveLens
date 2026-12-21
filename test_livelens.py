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
