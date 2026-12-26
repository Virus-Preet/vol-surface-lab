import numpy as np
import pytest

from src.black import black76
from src.density import (call_from_density, lognormal_rnd, moments, put_from_density,
                         rnd_from_fit, svi_density_diagnostics, ssvi_density_diagnostics,
                         tail_probs)
from src.ssvi import SSVIFit, fit_ssvi, total_variance
from src.svi import fit_svi_slice, svi_w


def _flat_fit(T: float, sigma: float) -> SSVIFit:
    return SSVIFit(T=np.array([T]), theta=np.array([sigma ** 2 * T]),
                   rho=0.0, eta=0.0, gamma=0.5)


def test_flat_volatility_reproduces_the_lognormal_density():
    T, sigma, F = 0.5, 0.6, 100.0
    K, q = rnd_from_fit(_flat_fit(T, sigma), T, F, np.linspace(-2.0, 2.0, 40001))
    assert np.max(np.abs(q - lognormal_rnd(F, T, sigma, K))) < 1e-10


def test_flat_volatility_density_reprices_black76():
    T, sigma, F = 0.5, 0.35, 100.0
    K, q = rnd_from_fit(_flat_fit(T, sigma), T, F)
    strikes = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
    from_density = call_from_density(K, q, strikes)
    from_model = black76(F, strikes, T, sigma, 1.0, "C")
    assert np.allclose(from_density, from_model, rtol=1e-6)


def test_density_of_a_fitted_surface_integrates_to_one_and_prices_calls():
    rng = np.random.default_rng(3)
    T_exp = np.array([0.10, 0.25, 0.50, 1.00])
    theta = np.array([0.010, 0.025, 0.050, 0.100])
    k = np.concatenate([np.linspace(-0.6, 0.6, 25) for _ in T_exp])
    T = np.repeat(T_exp, 25)
    iv = np.sqrt(total_variance(k, np.repeat(theta, 25), -0.3, 0.7, 0.5) / T)
    iv = iv + rng.normal(0.0, 0.0005, iv.size)
    fit = fit_ssvi(k, T, iv, n_starts=3)

    F = 100.0
    for T_i in (0.25, 1.00):
        dg = ssvi_density_diagnostics(fit, T_i, F, np.array([80.0, 95.0, 100.0, 105.0, 125.0]))
        assert dg["mass"] == pytest.approx(1.0, abs=1e-4)
        assert dg["mean_over_F"] == pytest.approx(1.0, abs=1e-4)
        assert dg["max_rel_repricing_error"] < 1e-3
        assert dg["min_density"] >= 0.0


def test_density_of_a_fitted_svi_slice_reprices_itself():
    k = np.linspace(-0.7, 0.7, 41)
    T = 0.5
    iv = np.sqrt(svi_w(k, 0.02, 0.08, -0.3, 0.05, 0.2) / T)
    sl = fit_svi_slice(k, np.full_like(k, T), iv, n_starts=3)
    dg = svi_density_diagnostics(sl, T, 100.0, np.array([70.0, 90.0, 100.0, 115.0, 140.0]))
    assert dg["mass"] == pytest.approx(1.0, abs=1e-4)
    assert dg["mean_over_F"] == pytest.approx(1.0, abs=1e-4)
    assert dg["max_rel_repricing_error"] < 1e-3
    assert dg["min_density"] >= 0.0


def test_put_from_density_matches_call_from_density_by_parity():
    T, sigma, F = 0.4, 0.45, 100.0
    K, q = rnd_from_fit(_flat_fit(T, sigma), T, F)
    strikes = np.array([85.0, 100.0, 115.0])
    c = call_from_density(K, q, strikes)
    p = put_from_density(K, q, strikes)
    assert np.allclose(c - p, F - strikes, atol=1e-4)


def test_moments_and_tails_of_a_flat_density():
    T, sigma, F = 0.5, 0.2, 100.0
    K, q = rnd_from_fit(_flat_fit(T, sigma), T, F)
    mom = moments(K, q)
    assert mom["mass"] == pytest.approx(1.0, abs=1e-6)
    assert mom["mean"] == pytest.approx(F, abs=1e-4)
    assert mom["std"] == pytest.approx(F * np.sqrt(np.exp(sigma ** 2 * T) - 1.0), rel=1e-3)
    tails = tail_probs(K, q, F, lo=0.8, hi=1.25)
    assert 0.0 < tails["below_0.8x"] < 0.5
    assert 0.0 < tails["above_1.25x"] < 0.5
