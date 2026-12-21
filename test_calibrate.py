import numpy as np
import pytest
import calibrate as C
import metrics as M


def overconfident(n=2000, seed=0):
    """True P(AI) = sigmoid(z); the detector reports sigmoid(4z): same ranking, far too confident."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, n)
    y = (rng.random(n) < C.sigmoid(z)).astype(int)
    return y, C.sigmoid(4 * z)


def test_temperature_recovers_known_overconfidence():
    y, s = overconfident()
    t = C.fit_temperature(y, s)
    assert t == pytest.approx(4, rel=0.15)
    p = C.apply_temperature(s, t)
    assert C.ece(y, p) < C.ece(y, s) / 2
    assert M.auc(y, p) == pytest.approx(M.auc(y, s))  # ranking unchanged


def test_platt_improves_calibration():
    y, s = overconfident(seed=1)
    a, b = C.fit_platt(y, s)
    assert a == pytest.approx(0.25, rel=0.2) and abs(b) < 0.2
    assert C.ece(y, C.apply_platt(s, (a, b))) < C.ece(y, s) / 2


def test_ece_perfect_and_bad():
    assert C.ece([0, 1], [0.0, 1.0]) == 0
    assert C.ece([0, 0, 0, 0], [0.95] * 4) == pytest.approx(0.95)


def test_uncertain_band_respects_targets():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(500), np.ones(500)].astype(int)
    p = np.clip(np.r_[rng.normal(0.3, 0.15, 500), rng.normal(0.7, 0.15, 500)], 0, 1)
    lo, hi = C.uncertain_band(y, p, target_fpr=0.05, max_fnr=0.2)
    assert lo <= hi
    assert np.mean(p[y == 0] > hi) <= 0.05 and np.mean(p[y == 1] < lo) <= 0.2
