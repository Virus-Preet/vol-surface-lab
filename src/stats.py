"""The multiple-testing toolkit, shared by every test in this lab."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def tstat(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return np.nan
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(n))) if sd > 0 else np.nan


def newey_west_tstat(x, lags: int = 6) -> float:
    """t-statistic of the mean with a Bartlett-kernel HAC variance."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return np.nan
    e = x - x.mean()
    gamma0 = float(e @ e) / n
    var = gamma0
    for j in range(1, min(lags, n - 1) + 1):
        w = 1.0 - j / (lags + 1.0)
        var += 2.0 * w * float(e[j:] @ e[:-j]) / n
    if var <= 0:
        return np.nan
    return float(x.mean() / np.sqrt(var / n))


def pvalues_two_sided(t, df):
    return 2.0 * sps.t.sf(np.abs(np.asarray(t, dtype=float)), df)


def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def benjamini_yekutieli(p):
    p = np.asarray(p, dtype=float)
    c_m = float(np.sum(1.0 / np.arange(1, p.size + 1)))
    return np.clip(benjamini_hochberg(p) * c_m, 0.0, 1.0)


def holm(p):
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def bonferroni(p):
    return np.clip(np.asarray(p, dtype=float) * np.asarray(p).size, 0.0, 1.0)


def _draw_index(rng, n: int, block: int) -> np.ndarray:
    if block <= 1:
        return rng.integers(0, n, size=n)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def bootstrap_max_t(X, B: int = 2000, seed: int = 7, block: int = 1, min_obs: int = 24) -> dict:
    """Joint max-t null: demean every column, then resample whole rows (months/days)
    across all columns at once so their cross-sectional correlation is preserved."""
    X = np.asarray(X, dtype=float)
    T, M = X.shape
    obs_mask = ~np.isnan(X)
    cnt0 = obs_mask.sum(axis=0)
    mu0 = np.nansum(X, axis=0) / np.maximum(cnt0, 1)
    sd0 = np.sqrt(np.nansum((X - mu0) ** 2, axis=0) / np.maximum(cnt0 - 1, 1))
    t_obs = mu0 / (sd0 / np.sqrt(np.maximum(cnt0, 1)))

    Z = np.where(obs_mask, X - mu0, 0.0).astype(np.float32)
    mask = obs_mask.astype(np.float32)
    rng = np.random.default_rng(seed)
    max_null = np.empty(B)
    exceed = np.zeros(M, dtype=np.int64)
    for b in range(B):
        idx = _draw_index(rng, T, block)
        zb, mb = Z[idx], mask[idx]
        cnt = mb.sum(axis=0)
        s = zb.sum(axis=0)
        ss = (zb * zb).sum(axis=0)
        var = (ss - s * s / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1)
        ok = (cnt >= min_obs) & (var > 0)
        tb = np.where(ok, s / np.sqrt(np.maximum(cnt, 1) * np.maximum(var, 1e-12)), 0.0)
        max_null[b] = tb.max()
        exceed += (np.abs(tb) >= np.abs(t_obs))
    return {
        "t_obs": t_obs,
        "max_null": max_null,
        "p_boot": (1.0 + exceed) / (B + 1.0),
        "p_max": float((1.0 + (max_null >= t_obs.max()).sum()) / (B + 1.0)),
        "threshold_95": float(np.quantile(max_null, 0.95)),
    }
