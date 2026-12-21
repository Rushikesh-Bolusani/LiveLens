import numpy as np
import pytest
import metrics as M

# Hand example: 3 real (0.1, 0.4, 0.35), 3 AI (0.8, 0.7, 0.3).
# Pairs (AI > real): 0.8 beats 3, 0.7 beats 3, 0.3 beats 1 (0.1) -> 7/9.
Y = [0, 0, 0, 1, 1, 1]
S = [0.1, 0.4, 0.35, 0.8, 0.7, 0.3]


def test_auc_hand_computed():
    assert M.auc(Y, S) == pytest.approx(7 / 9)
    assert M.auc([0, 1], [0.2, 0.9]) == 1.0 and M.auc([0, 1], [0.9, 0.2]) == 0.0


def test_eer_hand_computed():
    assert M.eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0)  # perfectly separated
    # Threshold 0.4 -> FPR 1/3 (0.4 flagged), FNR 1/3 (0.3 missed): curves cross at 1/3.
    assert M.eer(Y, S) == pytest.approx(1 / 3)
    assert M.eer([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)  # no information


def test_rates_and_threshold_for_fpr():
    r = M.rates(Y, S, 0.5)  # flags 0.8, 0.7 -> tp 2, fp 0, fn 1, tn 3
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 0, 1, 3)
    assert r["fpr"] == 0 and r["recall"] == pytest.approx(2 / 3) and r["accuracy"] == pytest.approx(5 / 6)
    assert M.threshold_for_fpr(Y, S, 0.0) == 0.7  # lowest threshold with no human flagged
    assert M.threshold_for_fpr(Y, S, 0.34) == 0.4  # one human (0.4) allowed


def test_bootstrap_ci_contains_point_and_respects_groups():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100), np.ones(100)]
    s = np.r_[rng.normal(0.3, 0.15, 100), rng.normal(0.7, 0.15, 100)]
    lo, hi = M.bootstrap_ci(M.auc, y, s, n=300)
    assert lo <= M.auc(y, s) <= hi and hi - lo < 0.1
    # 20 groups (e.g. speakers) with a shared per-group offset: samples inside a group are not independent,
    # so resampling whole groups must give a wider CI than pretending all 200 samples are independent.
    g = np.arange(200) // 10
    s2 = s + rng.normal(0, 0.2, 20)[g]
    lo_i, hi_i = M.bootstrap_ci(M.auc, y, s2, n=300)
    lo_g, hi_g = M.bootstrap_ci(M.auc, y, s2, n=300, groups=g)
    assert hi_g - lo_g > hi_i - lo_i
