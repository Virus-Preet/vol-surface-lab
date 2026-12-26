import numpy as np
import pytest

from src.black import (YEAR_MS, black76, forward_from_price, iv_from_price,
                       iv_from_price_vec, parity_forward, vega)


def test_put_call_parity():
    F, K, T, sigma, df = 100.0, 105.0, 0.5, 0.25, 0.98
    c = black76(F, K, T, sigma, df, "C")
    p = black76(F, K, T, sigma, df, "P")
    assert c - p == pytest.approx(df * (F - K), abs=1e-10)


def test_iv_round_trip():
    for cp in ("C", "P"):
        price = black76(100.0, 95.0, 0.7, 0.33, 1.0, cp)
        assert iv_from_price(price, 100.0, 95.0, 0.7, 1.0, cp) == pytest.approx(0.33, abs=1e-9)


def test_iv_is_nan_outside_the_reachable_band():
    assert np.isnan(iv_from_price(0.0, 100.0, 90.0, 0.5, 1.0, "C"))      # below intrinsic
    assert np.isnan(iv_from_price(500.0, 100.0, 90.0, 0.5, 1.0, "C"))    # above the cap
    assert np.isnan(iv_from_price(1.0, 100.0, 90.0, 1e-9, 1.0, "C"))     # at expiry
    assert np.isnan(iv_from_price(np.nan, 100.0, 90.0, 0.5, 1.0, "C"))


def test_parity_forward_recovers_forward_and_discount():
    F, df = 100.0, 0.97
    K = np.linspace(80.0, 120.0, 21)
    F_hat, df_hat = parity_forward(K, df * (F - K))
    assert F_hat == pytest.approx(F, rel=1e-12)
    assert df_hat == pytest.approx(df, rel=1e-12)


def test_vega_matches_finite_difference():
    F, K, T, sigma, df = 100.0, 98.0, 0.4, 0.3, 1.0
    h = 1e-6
    fd = (black76(F, K, T, sigma + h, df, "C") - black76(F, K, T, sigma - h, df, "C")) / (2 * h)
    assert vega(F, K, T, sigma, df) == pytest.approx(fd, rel=1e-6)


def test_year_ms_is_a_julian_year():
    assert YEAR_MS == pytest.approx(365.25 * 86400 * 1000)


def test_forward_from_price_inverts_black76_for_calls_and_puts():
    F = np.array([80_000.0, 90_000.0])
    K = np.array([84_000.0, 84_000.0])
    T = np.array([0.25, 1.0])
    sigma = np.array([0.5, 0.4])
    for cp in ("C", "P"):
        price = black76(F, K, T, sigma, 1.0, cp)
        got = forward_from_price(K, T, sigma, price, np.full(2, cp == "C"), 0.5 * F, 2.0 * F)
        assert np.allclose(got, F, rtol=1e-9)


def test_forward_from_price_is_nan_when_no_forward_reaches_the_price():
    K, T, sigma = np.array([84_000.0]), np.array([1.0]), np.array([0.4])
    # a call cannot cost more than the forward itself
    got = forward_from_price(K, T, sigma, np.array([500_000.0]), np.array([True]),
                             np.array([50_000.0]), np.array([120_000.0]))
    assert np.isnan(got[0])


def test_vectorised_inversion_matches_the_scalar_one():
    rng = np.random.default_rng(11)
    n = 200
    F = rng.uniform(50.0, 200.0, n)
    K = F * np.exp(rng.uniform(-0.4, 0.4, n))
    T = rng.uniform(1 / 365, 1.5, n)
    sigma = rng.uniform(0.1, 1.2, n)
    is_call = rng.random(n) < 0.5
    price = np.where(is_call, black76(F, K, T, sigma, 1.0, "C"),
                     black76(F, K, T, sigma, 1.0, "P"))
    vec = iv_from_price_vec(price, F, K, T, is_call)
    for i in range(n):
        cp = "C" if is_call[i] else "P"
        assert vec[i] == pytest.approx(iv_from_price(price[i], F[i], K[i], T[i], 1.0, cp),
                                       abs=1e-9)


def test_vectorised_inversion_is_nan_where_the_scalar_one_is():
    F = np.array([100.0, 100.0, 100.0, 100.0])
    K = np.array([90.0, 90.0, 90.0, 90.0])
    T = np.array([0.5, 0.5, 1e-9, 0.5])
    price = np.array([0.0, 500.0, 1.0, np.nan])
    out = iv_from_price_vec(price, F, K, T, np.array([True, True, True, True]))
    assert np.all(np.isnan(out))
