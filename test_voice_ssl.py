import numpy as np

import voice_ssl as V
from tools.train_voice import split_of


def test_loudness_normalisation_removes_volume():
    x = np.random.default_rng(0).normal(0, 0.1, 16000).astype("float32")
    a, b = V.normalise(x), V.normalise(x * 0.05)  # same sound, 20x quieter
    assert np.allclose(a, b, atol=1e-5) and abs(np.sqrt(np.mean(a ** 2)) - V.TARGET_RMS) < 1e-4
    assert not V.normalise(np.zeros(100, "float32")).any()  # silence stays silence


def test_windows():
    assert [len(w) for w in V.windows(np.ones(1000))] == [V.WIN]  # short clip repeated to one window
    assert len(V.windows(np.ones(V.WIN * 2 + V.WIN // 2))) == 3  # a 2 s tail counts
    assert len(V.windows(np.ones(V.WIN * 2 + 100))) == 2  # a tiny tail is dropped
    assert len(V.windows(np.ones(V.WIN * 20), max_windows=8)) == 8 and V.windows(np.ones(0)) == []


def test_group_split_is_deterministic_and_disjoint():
    groups = [f"itw:speaker{i}" for i in range(200)]
    s = [split_of(g) for g in groups]
    assert s == [split_of(g) for g in groups] and {"train", "dev", "test"} == set(s)
    assert 0.1 < s.count("test") / len(s) < 0.3


def test_playback_chain_keeps_length_and_changes_sound():
    from tools.train_voice import playback_chain
    x = np.random.default_rng(1).normal(0, 0.1, V.WIN).astype("float32")
    y = playback_chain(x, np.random.default_rng(2))
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all() and not np.allclose(x, y, atol=1e-3)


def test_enhancement_chain_presets_and_random():
    from tools.enhance_chain import PRESETS, chain16, enhance
    x = np.random.default_rng(1).normal(0, 0.1, V.WIN).astype("float32")
    y = chain16(x, np.random.default_rng(3))
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    for p in PRESETS.values():  # fixed presets are deterministic apart from the noise floor
        z = enhance(np.tile(x, 3), np.random.default_rng(0), 48000, p)
        assert z.shape == (3 * V.WIN,) and np.isfinite(z).all() and np.abs(z).max() <= 0.55
