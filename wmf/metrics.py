"""AUROC per time step, with a bootstrap over episodes."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auroc_per_step(scores, fail, n_boot=200, seed=0):
    """scores: [N, T] failure scores (higher = more likely to fail); fail: [N] in {0,1}.
    Returns arrays (auroc, lo, hi) of length T (95 % percentile bootstrap)."""
    N, T = scores.shape
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, N, N) for _ in range(n_boot)]
    au, lo, hi = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        s = scores[:, t]
        au[t] = roc_auc_score(fail, s)
        bs = [roc_auc_score(fail[b], s[b]) for b in boots if 0 < fail[b].sum() < len(b)]
        lo[t], hi[t] = np.percentile(bs, [2.5, 97.5])
    return au, lo, hi


def write_rows(rows, method, au, lo, hi, T_total=50):
    for t in range(len(au)):
        rows.append({"method": method, "t": t, "steps_left": T_total - t,
                     "auroc": round(float(au[t]), 4), "lo": round(float(lo[t]), 4), "hi": round(float(hi[t]), 4)})
