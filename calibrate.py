"""Calibration (plan L4). Fit on DEV scores only, then apply to test and live scores.
Labels: 1 = AI. Scores: raw P(AI) from a detector."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_platt(y, s):
    """Platt scaling: P = sigmoid(a * logit(s) + b). Returns (a, b)."""
    lr = LogisticRegression(alpha=1e-6).fit(logit(s).reshape(-1, 1), np.asarray(y))  # near-unregularised
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fit_temperature(y, s):
    """Temperature scaling: P = sigmoid(logit(s) / T). One parameter, keeps the ranking (AUC) unchanged."""
    z, y = logit(s), np.asarray(y, float)

    def nll(t):
        p = np.clip(sigmoid(z / t), EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    return float(minimize_scalar(nll, bounds=(0.05, 100), method="bounded").x)


def apply_platt(s, ab):
    return sigmoid(ab[0] * logit(s) + ab[1])


def apply_temperature(s, t):
    return sigmoid(logit(s) / t)


def ece(y, p, bins=10):
    """Expected calibration error: average |accuracy - confidence| over equal-width probability bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def uncertain_band(y, p, target_fpr=0.05, max_fnr=0.2):
    """Band (lo, hi) on calibrated dev scores: above hi -> 'Likely AI' with FPR <= target; below lo -> 'Likely human'
    with at most max_fnr of AI texts called human. Between = 'Uncertain'."""
    y, p = np.asarray(y), np.asarray(p, float)
    hi = next((t for t in np.unique(p) if np.mean(p[y == 0] > t) <= target_fpr), 1.0)
    lo = max((t for t in np.unique(p) if np.mean(p[y == 1] < t) <= max_fnr), default=0.0)
    return float(min(lo, hi)), float(hi)
