"""Risk-neutral density extraction from a fitted total-variance surface.

Breeden-Litzenberger says the risk-neutral density is the second derivative of
the call price in the strike.  Written in terms of the total implied variance
``w(k)`` that becomes

    p(k) = g(k) / sqrt(2*pi*w) * exp(-d^2 / 2),   d = -k / sqrt(w) - sqrt(w) / 2
    q(K) = p(k) / K                                  (density in strike space)

with ``g`` Durrleman's function from :mod:`src.ssvi`.  The whole construction is
only trustworthy if ``g >= 0`` everywhere, and the only way to be sure the
normalisation is right is to reprice: integrating the payoff against ``q`` must
return the Black-76 price of the same surface.  ``d`` is Black's ``d2`` — with a
flat volatility the formula has to collapse to the lognormal density, and the
minus sign on the second term is what makes that happen.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid

from src.black import black76
from src.ssvi import SSVIFit, d2w_dk2, dw_dk, total_variance
from src.svi import svi_d2w_dk2, svi_dw_dk, svi_w

WIDE_K = np.linspace(-6.0, 6.0, 24001)


def density_log_moneyness(k, w, w1, w2):
    """Density of log-moneyness ``k = ln(K/F)`` implied by ``w(k)``."""
    g = (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2
    d = -k / np.sqrt(w) - 0.5 * np.sqrt(w)
    return g / np.sqrt(2.0 * np.pi * w) * np.exp(-0.5 * d * d)


def rnd_from_variance(k, w, w1, w2, F: float):
    """Strike-space density from a total-variance curve and its first two derivatives."""
    k = np.asarray(k, dtype=float)
    return F * np.exp(k), density_log_moneyness(k, w, w1, w2) / (F * np.exp(k))


def rnd_from_fit(fit: SSVIFit, T: float, F: float, k_grid: np.ndarray | None = None):
    """Strike-space risk-neutral density ``q(K)`` at expiry ``T``."""
    k = WIDE_K if k_grid is None else np.asarray(k_grid, dtype=float)
    theta = float(fit.theta_at(T))
    return rnd_from_variance(k, total_variance(k, theta, fit.rho, fit.eta, fit.gamma),
                             dw_dk(k, theta, fit.rho, fit.eta, fit.gamma),
                             d2w_dk2(k, theta, fit.rho, fit.eta, fit.gamma), F)


def lognormal_rnd(F: float, T: float, sigma: float, K):
    """Black-76 (lognormal) density with a flat volatility, for comparison."""
    K = np.asarray(K, dtype=float)
    s = sigma * np.sqrt(T)
    d2 = (np.log(F / K) - 0.5 * s * s) / s
    return np.exp(-0.5 * d2 * d2) / (np.sqrt(2.0 * np.pi) * s * K)


def call_from_density(K, q, strikes):
    """``E[max(S_T - K, 0)]`` by integrating the payoff against the density."""
    K = np.asarray(K, dtype=float)
    q = np.asarray(q, dtype=float)
    out = []
    for strike in np.atleast_1d(strikes):
        payoff = np.maximum(K - strike, 0.0)
        out.append(float(trapezoid(payoff * q, K)))
    return np.array(out)


def put_from_density(K, q, strikes):
    K = np.asarray(K, dtype=float)
    q = np.asarray(q, dtype=float)
    out = []
    for strike in np.atleast_1d(strikes):
        out.append(float(trapezoid(np.maximum(strike - K, 0.0) * q, K)))
    return np.array(out)


def moments(K, q) -> dict:
    K = np.asarray(K, dtype=float)
    q = np.asarray(q, dtype=float)
    mass = float(trapezoid(q, K))
    mean = float(trapezoid(K * q, K))
    second = float(trapezoid(K * K * q, K))
    return {"mass": mass, "mean": mean, "second": second,
            "std": float(np.sqrt(max(second - mean * mean, 0.0)))}


def tail_probs(K, q, F: float, lo: float = 0.5, hi: float = 1.5) -> dict:
    K = np.asarray(K, dtype=float)
    q = np.asarray(q, dtype=float)
    return {
        f"below_{lo:g}x": float(trapezoid(np.where(K <= lo * F, q, 0.0), K)),
        f"above_{hi:g}x": float(trapezoid(np.where(K >= hi * F, q, 0.0), K)),
    }


def density_diagnostics(T: float, F: float, strikes, iv_at, rnd_at, df: float = 1.0) -> dict:
    """Repricing validation of an extracted density.

    ``iv_at(k)`` prices the model curve in implied-volatility terms and
    ``rnd_at()`` returns ``(K, q)``; the call prices integrated from ``q`` must
    match the Black-76 prices of the same curve, and that identity is what
    proves the density is the right one rather than merely a plausible curve.
    """
    K, q = rnd_at()
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    from_density = call_from_density(K, q, strikes)
    iv = np.asarray(iv_at(np.log(strikes / F)), dtype=float)
    from_model = black76(F, strikes, T, iv, df, "C")
    rel = np.abs(from_density - from_model) / np.maximum(from_model, 1e-12)
    mom = moments(K, q)
    return {
        "T": float(T),
        "F": float(F),
        "mass": mom["mass"],
        "mean": mom["mean"],
        "mean_over_F": mom["mean"] / F,
        "std": mom["std"],
        "max_rel_repricing_error": float(rel.max()),
        "median_rel_repricing_error": float(np.median(rel)),
        "min_density": float(q.min()),
        "n_strikes_checked": int(strikes.size),
    }


def ssvi_density_diagnostics(fit: SSVIFit, T: float, F: float, strikes, df: float = 1.0) -> dict:
    """:func:`density_diagnostics` for a fitted SSVI surface."""
    return density_diagnostics(T, F, strikes, lambda k: fit.iv(k, T),
                               lambda: rnd_from_fit(fit, T, F), df)


def svi_density_diagnostics(slice_fit: dict, T: float, F: float, strikes, df: float = 1.0) -> dict:
    """:func:`density_diagnostics` for one fitted raw-SVI slice."""
    p = (slice_fit["a"], slice_fit["b"], slice_fit["rho"], slice_fit["m"], slice_fit["s"])

    def iv_at(k):
        return np.sqrt(np.maximum(svi_w(k, *p), 1e-16) / T)

    def rnd_at():
        k = WIDE_K
        return rnd_from_variance(k, svi_w(k, *p), svi_dw_dk(k, *p), svi_d2w_dk2(k, *p), F)

    return density_diagnostics(T, F, strikes, iv_at, rnd_at, df)
