"""Biostatistics helpers: bootstrap CI, Kendall's W, rank agreement."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata, kendalltau, spearmanr


def bootstrap_ci(x, stat=np.median, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.choice(x, x.size, replace=True)) for _ in range(n_boot)])
    return float(stat(x)), float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def kendall_w(M):
    """Kendall's W for an (m raters x n items) score matrix, with the tie correction (sum of t^3 - t per rater)."""
    M = np.asarray(M, float)
    m, n = M.shape
    R = np.apply_along_axis(rankdata, 1, M)
    S = ((R.sum(axis=0) - R.sum() / n) ** 2).sum()
    T = 0.0
    for row in M:
        _, c = np.unique(row, return_counts=True)
        T += float((c ** 3 - c).sum())
    return float(12 * S / (m ** 2 * (n ** 3 - n) - m * T))


def spearman_ci(x, y, n_boot=2000, seed=0):
    """Spearman rho with a percentile bootstrap interval (resampling runs)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    rho = lambda a, b: float(spearmanr(a, b).statistic)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, x.size, x.size)
        r = rho(x[i], y[i])
        if r == r:
            bs.append(r)
    return rho(x, y), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def tau(a, b):
    t = kendalltau(a, b).statistic
    return float(t) if t == t else 0.0
