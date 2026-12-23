"""Score the shipped voice head on the same clips recorded under two speaker-chain settings (paired comparison).
  python tools/compare_chain.py loopback_test2 loopback_test2_noenh"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import voice_ssl as V  # noqa: E402
from metrics import auc, eer  # noqa: E402
from tools.train_voice import loopback_set, predict  # noqa: E402

if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", r"D:\Downloads\LiveLens_app_v2\hf_cache")
    h = V.head()
    for name in sys.argv[1:]:
        X, y, spk, _ = loopback_set(name)
        s = predict(h, X)
        print(f"{name}: n={len(y)} AUC {auc(y, s):.3f} EER {eer(y, s):.1%} "
              f"FPR@0.5 {np.mean(s[y == 0] > 0.5):.1%} FNR@0.5 {np.mean(s[y == 1] <= 0.5):.1%} "
              f"FPR@0.8 {np.mean(s[y == 0] > 0.8):.1%} FNR@0.8 {np.mean(s[y == 1] <= 0.8):.1%}")
