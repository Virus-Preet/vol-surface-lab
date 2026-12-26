"""Natural SSVI volatility surfaces.

Total implied variance for log-moneyness ``k = ln(K/F)`` and expiry ``T``:

    w(k, T) = theta(T)/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))
    phi(theta) = eta / theta**gamma

Three global parameters (``rho``, ``eta``, ``gamma``) plus one ``theta`` per
expiry.  The fit constrains ``theta`` to be non-decreasing in ``T``; whether the
resulting surface really is free of butterfly and calendar arbitrage is then
*measured* on a numerical grid by :func:`arbitrage_report` rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

K_GRID = np.linspace(-3.0, 3.0, 601)


def phi(theta, eta: float, gamma: float):
    return eta / np.power(theta, gamma)


def total_variance(k, theta, rho: float, eta: float, gamma: float):
    p = phi(theta, eta, gamma)
    x = p * k + rho
    return 0.5 * theta * (1.0 + rho * p * k + np.sqrt(x * x + 1.0 - rho * rho))


def dw_dk(k, theta, rho: float, eta: float, gamma: float):
    p = phi(theta, eta, gamma)
    x = p * k + rho
    return 0.5 * theta * p * (rho + x / np.sqrt(x * x + 1.0 - rho * rho))


def d2w_dk2(k, theta, rho: float, eta: float, gamma: float):
    p = phi(theta, eta, gamma)
    x = p * k + rho
    s = np.sqrt(x * x + 1.0 - rho * rho)
    return 0.5 * theta * p * p * (1.0 - rho * rho) / (s * s * s)


def durrleman_g_from_w(k, w, w1, w2):
    """Durrleman's function from a total-variance curve and its first two
    derivatives.  ``g >= 0`` for all k is the butterfly no-arbitrage condition:
    it is the numerator of the risk-neutral density, so a negative value is a
    negative probability."""
    term = 1.0 - k * w1 / (2.0 * w)
    return term * term - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2


def durrleman_g(k, theta, rho: float, eta: float, gamma: float):
    """Durrleman's function for the SSVI slice with parameters ``theta`` and the
    fitted global shape."""
    w = total_variance(k, theta, rho, eta, gamma)
    w1 = dw_dk(k, theta, rho, eta, gamma)
    w2 = d2w_dk2(k, theta, rho, eta, gamma)
    return durrleman_g_from_w(k, w, w1, w2)


@dataclass
class SSVIFit:
    """A fitted surface.  ``T`` and ``theta`` are aligned and sorted by expiry."""

    T: np.ndarray
    theta: np.ndarray
    rho: float
    eta: float
    gamma: float
    rmse: float = float("nan")
    mae: float = float("nan")
    n_obs: int = 0
    starts: list = field(default_factory=list)

    def theta_at(self, T):
        """Monotone linear interpolation of theta in T (flat outside the fitted range)."""
        return np.interp(T, self.T, self.theta)

    def w(self, k, T):
        return total_variance(k, self.theta_at(T), self.rho, self.eta, self.gamma)

    def iv(self, k, T):
        return np.sqrt(self.w(k, T) / np.asarray(T, dtype=float))

    def as_dict(self) -> dict:
        return {
            "T": [round(float(t), 6) for t in self.T],
            "theta": [round(float(t), 8) for t in self.theta],
            "rho": round(float(self.rho), 6),
            "eta": round(float(self.eta), 6),
            "gamma": round(float(self.gamma), 6),
            "rmse": round(float(self.rmse), 6),
            "mae": round(float(self.mae), 6),
            "n_obs": int(self.n_obs),
        }


def _unpack(p: np.ndarray, n_exp: int):
    theta = np.empty(n_exp)
    theta[0] = p[0]
    theta[1:] = p[0] + np.cumsum(p[1:n_exp])
    return theta, p[n_exp], p[n_exp + 1], p[n_exp + 2]


def fit_ssvi(k, T, iv, group=None, n_starts: int = 4, seed: int = 20261226,
             loss: str = "linear", f_scale: float = 1.0) -> SSVIFit:
    """Calibrate the surface to observed implied volatilities.

    ``k``, ``T``, ``iv`` are flat arrays of observations.  ``theta`` is
    reparameterised as ``theta_1 + cumsum(deltas)`` with ``deltas >= 0`` so the
    fitted term structure of total variance is monotone by construction.

    ``group`` labels the expiries when the observations of one expiry do not
    share a single ``T`` — an intraday panel, where every trade has its own time
    to expiry.  Each group then gets one ``theta``, reported at the group's
    median ``T``, while the residual is still evaluated at each row's own ``T``.
    """
    k = np.asarray(k, dtype=float)
    T = np.asarray(T, dtype=float)
    iv = np.asarray(iv, dtype=float)
    if group is None:
        expiries = np.unique(T)
        idx = np.searchsorted(expiries, T)
    else:
        _keys, idx = np.unique(np.asarray(group), return_inverse=True)
        expiries = np.array([float(np.median(T[idx == j])) for j in range(_keys.size)])
        order = np.argsort(expiries)
        remap = np.empty_like(order)
        remap[order] = np.arange(order.size)
        idx = remap[idx]
        expiries = expiries[order]
    n_exp = expiries.size

    def resid(p):
        theta, rho, eta, gamma = _unpack(p, n_exp)
        w = total_variance(k, theta[idx], rho, eta, gamma)
        return np.sqrt(np.maximum(w, 1e-16) / T) - iv

    w_atm = np.array([np.median(iv[idx == j] ** 2 * T[idx == j]) if np.any(idx == j) else np.nan
                      for j in range(n_exp)])
    if np.isnan(w_atm).any():
        w_atm = np.where(np.isnan(w_atm), np.nanmedian(w_atm), w_atm)
    theta0 = np.maximum.accumulate(w_atm)
    d0 = np.maximum(np.diff(theta0), 1e-6)

    lo = np.concatenate([[1e-8], np.zeros(n_exp - 1), [-0.999, 1e-4, 0.0]])
    hi = np.concatenate([[20.0], np.full(n_exp - 1, 20.0), [0.999, 100.0, 1.0]])

    rng = np.random.default_rng(seed)
    starts = [
        np.concatenate([[theta0[0]], d0, [-0.3, 1.0, 0.5]]),
        np.concatenate([[theta0[0]], d0, [-0.6, 0.5, 0.3]]),
        np.concatenate([[theta0[0]], d0, [-0.1, 2.0, 0.7]]),
    ]
    for _ in range(max(0, n_starts - len(starts))):
        starts.append(np.concatenate([[theta0[0]], d0,
                                      [rng.uniform(-0.8, 0.2), rng.uniform(0.3, 3.0), rng.uniform(0.2, 0.8)]]))
    starts = [np.clip(s, lo + 1e-9, hi - 1e-9) for s in starts]

    best, best_cost = None, np.inf
    for s in starts:
        res = least_squares(resid, s, bounds=(lo, hi), loss=loss, f_scale=f_scale,
                            x_scale="jac", max_nfev=4000)
        if res.cost < best_cost:
            best, best_cost = res, res.cost
    theta, rho, eta, gamma = _unpack(best.x, n_exp)
    r = resid(best.x)
    return SSVIFit(T=expiries, theta=theta, rho=float(rho), eta=float(eta), gamma=float(gamma),
                   rmse=float(np.sqrt(np.mean(r * r))), mae=float(np.mean(np.abs(r))),
                   n_obs=int(k.size), starts=[s.tolist() for s in starts[:1]])


def fit_ssvi_slice(k, T, iv, n_starts: int = 6, seed: int = 20261226) -> dict:
    """Fit one expiry as an SSVI slice: three free parameters (theta, rho, phi).

    With a single expiry ``phi(theta) = eta / theta**gamma`` collapses to one
    number, so the slice is fitted in ``phi`` directly and reported as
    ``eta = phi, gamma = 0`` to stay usable with the surface functions.  This is
    the intermediate rung of the fit ladder: the same slice family as the
    surface, but with the shape free per expiry instead of shared across them.

    ``T`` may be an array (an intraday panel, where the rows of one expiry have
    slightly different times to expiry); it is used row by row and reported as
    its median.
    """
    k = np.asarray(k, dtype=float)
    T = np.asarray(T, dtype=float)
    iv = np.asarray(iv, dtype=float)
    T_rep = float(np.median(T))
    w_atm = float(np.median(iv * iv * T))
    lo = np.array([1e-8, -0.999, 1e-4])
    hi = np.array([20.0, 0.999, 100.0])

    def resid(p):
        return np.sqrt(np.maximum(total_variance(k, p[0], p[1], p[2], 0.0), 1e-16) / T) - iv

    rng = np.random.default_rng(seed)
    starts = [np.array([w_atm, -0.3, 1.0]), np.array([w_atm, -0.6, 0.5]), np.array([w_atm, -0.1, 2.0])]
    for _ in range(max(0, n_starts - len(starts))):
        starts.append(np.array([w_atm, rng.uniform(-0.8, 0.2), rng.uniform(0.2, 3.0)]))
    best, best_cost = None, np.inf
    for s in starts:
        s = np.clip(s, lo + 1e-9, hi - 1e-9)
        res = least_squares(resid, s, bounds=(lo, hi), x_scale="jac", max_nfev=3000)
        if res.cost < best_cost:
            best, best_cost = res, res.cost
    theta, rho, phi_ = (float(v) for v in best.x)
    r = resid(best.x)
    grid = np.linspace(-1.5, 1.5, 601)
    g = durrleman_g(grid, theta, rho, phi_, 0.0)
    i = int(np.argmin(g))
    return {
        "T": T_rep, "theta": theta, "rho": rho, "eta": phi_, "gamma": 0.0,
        "n_obs": int(k.size),
        "rmse": float(np.sqrt(np.mean(r * r))), "mae": float(np.mean(np.abs(r))),
        "g_min": float(g[i]), "g_min_k": float(grid[i]),
        "frac_negative_g": float(np.mean(g < 0.0)),
        "butterfly_free": bool(g[i] >= 0.0),
    }


def fit_ssvi_slices(k, T, iv, n_starts: int = 6, seed: int = 20261226) -> list[dict]:
    """One :func:`fit_ssvi_slice` per expiry, sorted by expiry."""
    k = np.asarray(k, dtype=float)
    T = np.asarray(T, dtype=float)
    iv = np.asarray(iv, dtype=float)
    out = []
    for j, t in enumerate(np.unique(T)):
        m = T == t
        out.append(fit_ssvi_slice(k[m], T[m], iv[m], n_starts=n_starts, seed=seed + j))
    return out


def ssvi_slices_calendar_check(slices: list[dict], k_grid: np.ndarray | None = None) -> dict:
    """Calendar arbitrage across independently fitted SSVI slices."""
    grid = K_GRID if k_grid is None else np.asarray(k_grid, dtype=float)
    ordered = sorted(slices, key=lambda d: d["T"])
    if len(ordered) < 2:
        return {"pairs": 0, "violating_pairs": 0, "frac_violating_grid": 0.0,
                "min_dw": float("nan"), "min_dw_k": float("nan"), "worst_pair_T": []}
    w = np.array([total_variance(grid, d["theta"], d["rho"], d["eta"], d["gamma"]) for d in ordered])
    dw = np.diff(w, axis=0)
    j, i = np.unravel_index(int(np.argmin(dw)), dw.shape)
    return {
        "pairs": int(dw.shape[0]),
        "violating_pairs": int((dw < 0).any(axis=1).sum()),
        "frac_violating_grid": float((dw < 0).mean()),
        "min_dw": float(dw[j, i]),
        "min_dw_k": float(grid[i]),
        "worst_pair_T": [float(ordered[j]["T"]), float(ordered[j + 1]["T"])],
    }


def arbitrage_report(fit: SSVIFit, k_grid: np.ndarray | None = None) -> dict:
    """Measure butterfly and calendar arbitrage on a grid of log-moneyness.

    Returns the worst (smallest) Durrleman value per expiry, the worst calendar
    increment ``w(k, T_j+1) - w(k, T_j)`` over all k and adjacent expiries, and
    the grid point where each minimum occurs.
    """
    grid = K_GRID if k_grid is None else np.asarray(k_grid, dtype=float)
    g_min, g_at = [], []
    for j in range(fit.T.size):
        g = durrleman_g(grid, fit.theta[j], fit.rho, fit.eta, fit.gamma)
        i = int(np.argmin(g))
        g_min.append(float(g[i]))
        g_at.append(float(grid[i]))
    w = np.array([total_variance(grid, th, fit.rho, fit.eta, fit.gamma) for th in fit.theta])
    if fit.T.size > 1:
        dw = np.diff(w, axis=0)
        j, i = np.unravel_index(int(np.argmin(dw)), dw.shape)
        cal_min, cal_at = float(dw[j, i]), float(grid[i])
        cal_pair = [float(fit.T[j]), float(fit.T[j + 1])]
    else:
        cal_min, cal_at, cal_pair = float("nan"), float("nan"), []
    return {
        "k_grid": [float(grid[0]), float(grid[-1]), int(grid.size)],
        "g_min_per_expiry": [round(v, 6) for v in g_min],
        "g_min_k_per_expiry": [round(v, 4) for v in g_at],
        "g_min": round(float(np.min(g_min)), 6),
        "butterfly_free": bool(np.min(g_min) >= 0.0),
        "calendar_min_dw": round(cal_min, 8),
        "calendar_min_k": round(cal_at, 4),
        "calendar_min_pair": cal_pair,
        "calendar_free": bool(cal_min >= 0.0) if np.isfinite(cal_min) else True,
    }
