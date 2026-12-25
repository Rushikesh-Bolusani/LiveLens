import numpy as np

import livelens as L
from scoring import verdict
from tools import train_voice_r4 as T


def test_checks_replay_decide_early(monkeypatch):
    """The offline app-path replay must give the verdict the app's own voice Check gives on the same scores."""
    monkeypatch.setattr(L, "WINDOW", 0.0)
    s = [0.9, 0.2, None, 0.1, 0.05, 0.7, 0.65, 0.3]  # None = a silent 4 s piece
    for rule in (L.EARLY["voice"], (0.15, 0.6, 1), (0.3, 0.6, 2)):
        monkeypatch.setitem(L.EARLY, "voice", rule)
        got = T.checks([(1, s)], rule)
        assert len(got) == len(s) - L.CAP["voice"] + 1
        for k, (y, v, used) in enumerate(got):
            it = iter(s[k:])
            p, *_ = L.decide_early("voice", lambda: None, lambda sec: (np.ones(16), 16000), {"voice": lambda c: next(it)},
                                   every=0.01)
            assert y == 1 and v == verdict(p)


def test_check_stats_counts_wrong_readings():
    n, fp, fn, unc, used = T.check_stats([(0, "Likely AI", 1), (0, "Likely human", 2), (1, "Uncertain", 5), (1, None, 5)])
    assert (n, fp, fn, unc, used) == (3, 0.5, 0.0, 1 / 3, 8 / 3)
