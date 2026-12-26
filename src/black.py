"""Black-76 pricing on a forward, implied-volatility inversion and put-call parity."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

YEAR_MS = 365.25 * 86400 * 1000


def _d(F, K, T, sigma):
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s * s) / s
    return d1, d1 - s


def black76(F, K, T, sigma, df: float = 1.0, cp: str = "C"):
    """Black-76 price of a European option on a forward, scaled by the discount factor."""
    d1, d2 = _d(F, K, T, sigma)
    if cp == "C":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def vega(F, K, T, sigma, df: float = 1.0):
    """dPrice/dSigma."""
    d1, _ = _d(F, K, T, sigma)
    return df * F * norm.pdf(d1) * np.sqrt(T)


def iv_from_price(price, F, K, T, df: float = 1.0, cp: str = "C",
                  lo: float = 1e-4, hi: float = 10.0) -> float:
    """Implied volatility by Brent, or NaN when no volatility in ``[lo, hi]``
    reproduces the price.

    That includes prices below intrinsic and prices above what the largest
    volatility in the bracket can generate, which is what happens to a contract
    in its last minutes before expiry: the achievable price range collapses.
    """
    if not (np.isfinite(price) and np.isfinite(T) and T > 0):
        return np.nan
    f_lo = black76(F, K, T, lo, df, cp) - price
    f_hi = black76(F, K, T, hi, df, cp) - price
    if not (f_lo < 0.0 < f_hi):
        return np.nan
    return float(brentq(lambda s: black76(F, K, T, s, df, cp) - price, lo, hi,
                        xtol=1e-12, rtol=1e-12))


def iv_from_price_vec(price, F, K, T, is_call, df: float = 1.0,
                      lo: float = 1e-4, hi: float = 10.0, iters: int = 60):
    """Vectorised :func:`iv_from_price`: bisection in volatility over arrays of rows.

    A European price is increasing in volatility for both calls and puts, so the
    bracket update is the same either way.  Rows whose price is unreachable
    inside ``[lo, hi]`` — below intrinsic, above the cap, or at expiry — come
    back as NaN, exactly as the scalar version does.
    """
    price = np.asarray(price, dtype=float)
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    lo = np.broadcast_to(np.asarray(lo, dtype=float), price.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, dtype=float), price.shape).copy()

    def f(sigma):
        model = np.where(is_call, black76(F, K, T, sigma, df, "C"),
                         black76(F, K, T, sigma, df, "P"))
        return model - price

    with np.errstate(all="ignore"):
        f_lo, f_hi = f(lo), f(hi)
        ok = (np.isfinite(price) & (T > 0) & np.isfinite(f_lo) & np.isfinite(f_hi)
              & (f_lo < 0.0) & (f_hi > 0.0))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            above = f(mid) > 0.0
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def parity_forward(strikes, call_minus_put):
    """Least-squares (F, df) from C - P = df*F - df*K across the strikes of one expiry."""
    K = np.asarray(strikes, dtype=float)
    D = np.asarray(call_minus_put, dtype=float)
    A = np.vstack([np.ones_like(K), -K]).T
    coef, *_ = np.linalg.lstsq(A, D, rcond=None)
    df = float(coef[1])
    return float(coef[0] / df), df


def forward_from_price(K, T, sigma, price, is_call, lo, hi, iters: int = 45):
    """The forward that reproduces ``price`` at a *known* volatility, by bisection.

    Vectorised over rows; a call's price rises in the forward and a put's falls,
    so the bracket update flips with the option type.  Returns NaN where no
    forward in ``[lo, hi]`` reproduces the price.
    """
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    price = np.asarray(price, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    lo = np.broadcast_to(np.asarray(lo, dtype=float), K.shape).copy()
    hi = np.broadcast_to(np.asarray(hi, dtype=float), K.shape).copy()

    def f(F):
        model = np.where(is_call, black76(F, K, T, sigma, 1.0, "C"),
                         black76(F, K, T, sigma, 1.0, "P"))
        return model - price

    f_lo, f_hi = f(lo), f(hi)
    ok = (np.isfinite(f_lo) & np.isfinite(f_hi)
          & np.where(is_call, (f_lo < 0.0) & (f_hi > 0.0), (f_lo > 0.0) & (f_hi < 0.0)))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = np.where(is_call, f(mid) > 0.0, f(mid) < 0.0)
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)
