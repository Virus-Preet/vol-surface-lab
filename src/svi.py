"""Raw SVI slices — the unconstrained benchmark.

A raw SVI slice has five free parameters per expiry,

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2))

and is the standard flexible smile.  Nothing in it stops the fit from producing
a negative density or a term structure that runs backwards, which is the point:
fitting it next to the arbitrage-free surface measures what no-arbitrage costs
in fit quality, and how often the unconstrained answer is unusable.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from src.ssvi import K_GRID, durrleman_g_from_w


def svi_w(k, a, b, rho, m, s):
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def svi_dw_dk(k, a, b, rho, m, s):
    x = k - m
    return b * (rho + x / np.sqrt(x * x + s * s))


def svi_d2w_dk2(k, a, b, rho, m, s):
    x = k - m
    return b * s * s / np.power(x * x + s * s, 1.5)


def svi_g(k, a, b, rho, m, s):
    return durrleman_g_from_w(k, svi_w(k, a, b, rho, m, s),
                              svi_dw_dk(k, a, b, rho, m, s),
                              svi_d2w_dk2(k, a, b, rho, m, s))


def fit_svi_slice(k, T, iv, n_starts: int = 6, seed: int = 20261226) -> dict:
    """Least-squares fit of one expiry's smile in implied-volatility space.

    ``T`` may be an array (an intraday panel, where the rows of one expiry have
    slightly different times to expiry); it is used row by row and reported as
    its median.
    """
    k = np.asarray(k, dtype=float)
    T = np.asarray(T, dtype=float)
    iv = np.asarray(iv, dtype=float)
    T_rep = float(np.median(T))
    w = iv * iv * T
    w_min, w_max = float(w.min()), float(w.max())
    lo = np.array([-5.0, 1e-8, -0.999, -5.0, 1e-4])
    hi = np.array([5.0, 50.0, 0.999, 5.0, 5.0])

    def resid(p):
        return np.sqrt(np.maximum(svi_w(k, *p), 1e-16) / T) - iv

    span = max(w_max - w_min, 1e-6)
    rng = np.random.default_rng(seed)
    starts = [np.array([w_min - 0.1 * span, span, -0.3, 0.0, 0.1]),
              np.array([w_min - 0.5 * span, 0.5 * span, -0.7, 0.0, 0.05]),
              np.array([w_min - 0.1 * span, span, 0.2, 0.0, 0.3])]
    for _ in range(max(0, n_starts - len(starts))):
        starts.append(np.array([w_min - rng.uniform(0, 0.5) * span, rng.uniform(0.3, 1.5) * span,
                                rng.uniform(-0.9, 0.5), rng.uniform(-0.3, 0.3),
                                rng.uniform(0.02, 0.5)]))
    best, best_cost = None, np.inf
    for s in starts:
        s = np.clip(s, lo + 1e-9, hi - 1e-9)
        res = least_squares(resid, s, bounds=(lo, hi), x_scale="jac", max_nfev=3000)
        if res.cost < best_cost:
            best, best_cost = res, res.cost
    a, b, rho, m, s = best.x
    r = resid(best.x)
    grid = np.linspace(-1.5, 1.5, 601)
    g = svi_g(grid, a, b, rho, m, s)
    return {
        "a": float(a), "b": float(b), "rho": float(rho), "m": float(m), "s": float(s),
        "T": T_rep, "n_obs": int(k.size),
        "rmse": float(np.sqrt(np.mean(r * r))), "mae": float(np.mean(np.abs(r))),
        "g_min": float(g.min()), "g_min_k": float(grid[int(np.argmin(g))]),
        "frac_negative_g": float(np.mean(g < 0.0)),
        "butterfly_free": bool(g.min() >= 0.0),
    }


def svi_calendar_check(slices: list[dict], k_grid: np.ndarray | None = None) -> dict:
    """Calendar arbitrage across fitted slices: total variance must not fall as T rises."""
    grid = K_GRID if k_grid is None else np.asarray(k_grid, dtype=float)
    ordered = sorted(slices, key=lambda d: d["T"])
    w = np.array([svi_w(grid, d["a"], d["b"], d["rho"], d["m"], d["s"]) for d in ordered])
    if len(ordered) < 2:
        return {"pairs": 0, "violating_pairs": 0, "frac_violating_grid": 0.0, "min_dw": float("nan")}
    dw = np.diff(w, axis=0)
    violating = (dw < 0).any(axis=1)
    return {
        "pairs": int(dw.shape[0]),
        "violating_pairs": int(violating.sum()),
        "frac_violating_grid": float((dw < 0).mean()),
        "min_dw": float(dw.min()),
        "min_dw_k": float(grid[int(np.unravel_index(int(np.argmin(dw)), dw.shape)[1])]),
        "worst_pair_T": [float(ordered[int(np.unravel_index(int(np.argmin(dw)), dw.shape)[0])]["T"]),
                         float(ordered[int(np.unravel_index(int(np.argmin(dw)), dw.shape)[0]) + 1]["T"])],
    }
