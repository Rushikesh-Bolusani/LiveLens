"""Evaluation metrics. Labels: 1 = AI/fake, 0 = real/human. Scores: P(AI)."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def auc(y, s):
    return float(roc_auc_score(y, s))


def eer(y, s):
    """Equal error rate: where the false-positive rate equals the false-negative rate (linear interpolation on the ROC)."""
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.where(fnr <= fpr)[0][0]  # first ROC point where the curves have crossed
    if i == 0:
        return float(fpr[0])
    # interpolate between point i-1 (fnr > fpr) and i (fnr <= fpr)
    d0, d1 = fnr[i - 1] - fpr[i - 1], fnr[i] - fpr[i]
    t = d0 / (d0 - d1)
    return float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))


def rates(y, s, thr):
    """At 'AI if score >= thr': false-positive rate (humans flagged), recall, precision, accuracy."""
    y, pred = np.asarray(y), np.asarray(s) >= thr
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    return {"fpr": fp / max(fp + tn, 1), "recall": tp / max(tp + fn, 1),
            "precision": tp / (tp + fp) if tp + fp else float("nan"), "accuracy": (tp + tn) / len(y),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def threshold_for_fpr(y, s, target=0.05):
    """Lowest threshold whose false-positive rate on these (dev) samples is <= target."""
    y, s = np.asarray(y), np.asarray(s)
    for thr in np.unique(s):  # ascending; FPR only falls as thr rises
        if rates(y, s, thr)["fpr"] <= target:
            return float(thr)
    return float(np.inf)


def bootstrap_ci(metric, y, s, n=1000, seed=42, groups=None):
    """95% CI by resampling. Pass groups (speaker / clip / prompt ids) to resample whole groups, so the CI respects
    the independence unit. Resamples that contain a single class are skipped."""
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    ids = np.arange(len(y)) if groups is None else np.asarray(groups)
    uniq = np.unique(ids)
    by = {g: np.where(ids == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        idx = np.concatenate([by[g] for g in rng.choice(uniq, len(uniq))])
        if len(np.unique(y[idx])) == 2:
            vals.append(metric(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
