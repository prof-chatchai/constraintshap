# SPDX-License-Identifier: MIT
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


def cluster_bootstrap_ci(x, clusters, stat=np.mean, n_boot=2000, alpha=0.05, seed=0):
    """Percentile interval resampling whole clusters (e.g. seeds shared across P and profiles)."""
    x, clusters = np.asarray(x, float), np.asarray(clusters)
    ids = np.unique(clusters)
    parts = [x[clusters == c] for c in ids]
    rng = np.random.default_rng(seed)
    b = [stat(np.concatenate([parts[i] for i in rng.integers(0, ids.size, ids.size)])) for _ in range(n_boot)]
    return float(stat(x)), float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


TIE_DECIMALS = 6   # attributions closer than 1e-6 cost units are treated as tied (removes solver round-off)


def tau(a, b):
    """Kendall tau-b after rounding, so that floating-point noise around zero does not create order."""
    t = kendalltau(np.round(np.asarray(a, float), TIE_DECIMALS), np.round(np.asarray(b, float), TIE_DECIMALS)).statistic
    return float(t) if t == t else 0.0
