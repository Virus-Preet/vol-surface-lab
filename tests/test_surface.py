import numpy as np
import pandas as pd
import pytest

from src.ssvi import (
    SSVIFit,
    arbitrage_report,
    d2w_dk2,
    durrleman_g,
    dw_dk,
    fit_ssvi,
    fit_ssvi_slices,
    ssvi_slices_calendar_check,
    total_variance,
)
from src.svi import fit_svi_slice, svi_calendar_check, svi_d2w_dk2, svi_dw_dk, svi_g, svi_w

THETA = np.array([0.010, 0.025, 0.050, 0.100])
T_EXP = np.array([0.10, 0.25, 0.50, 1.00])
RHO, ETA, GAMMA = -0.30, 0.70, 0.50


def _synthetic_surface(n_per_expiry: int = 25, k_span: float = 0.6):
    k = np.concatenate([np.linspace(-k_span, k_span, n_per_expiry) for _ in T_EXP])
    T = np.repeat(T_EXP, n_per_expiry)
    theta = np.repeat(THETA, n_per_expiry)
    iv = np.sqrt(total_variance(k, theta, RHO, ETA, GAMMA) / T)
    return k, T, iv


def test_atm_total_variance_is_theta():
    for rho, eta, gamma in [(RHO, ETA, GAMMA), (0.2, 1.5, 0.3)]:
        assert float(total_variance(0.0, 0.04, rho, eta, gamma)) == pytest.approx(0.04)


def test_ssvi_derivatives_match_finite_differences():
    k = np.linspace(-1.5, 1.5, 13)
    h = 1e-5
    def w(x):
        return total_variance(x, 0.05, RHO, ETA, GAMMA)
    fd1 = (w(k + h) - w(k - h)) / (2 * h)
    fd2 = (w(k + h) - 2 * w(k) + w(k - h)) / h ** 2
    assert np.allclose(dw_dk(k, 0.05, RHO, ETA, GAMMA), fd1, rtol=1e-5, atol=1e-9)
    assert np.allclose(d2w_dk2(k, 0.05, RHO, ETA, GAMMA), fd2, rtol=1e-3, atol=1e-7)


def test_svi_derivatives_match_finite_differences():
    k = np.linspace(-1.5, 1.5, 13)
    a, b, rho, m, s = 0.02, 0.08, -0.3, 0.05, 0.2
    h = 1e-5
    def w(x):
        return svi_w(x, a, b, rho, m, s)
    fd1 = (w(k + h) - w(k - h)) / (2 * h)
    fd2 = (w(k + h) - 2 * w(k) + w(k - h)) / h ** 2
    assert np.allclose(svi_dw_dk(k, a, b, rho, m, s), fd1, rtol=1e-5, atol=1e-9)
    assert np.allclose(svi_d2w_dk2(k, a, b, rho, m, s), fd2, rtol=1e-3, atol=1e-7)


def test_fit_ssvi_reproduces_a_synthetic_surface():
    k, T, iv = _synthetic_surface()
    fit = fit_ssvi(k, T, iv, n_starts=3)
    assert fit.rmse < 1e-6
    assert np.all(np.diff(fit.theta) >= -1e-12)
    assert np.allclose(fit.iv(k, T), iv, atol=1e-5)


def test_group_argument_is_equivalent_when_T_is_constant_per_expiry():
    k, T, iv = _synthetic_surface()
    group = np.repeat(np.arange(T_EXP.size), 25)
    a = fit_ssvi(k, T, iv, n_starts=3)
    b = fit_ssvi(k, T, iv, group=group, n_starts=3)
    assert np.allclose(a.theta, b.theta, atol=1e-8)
    assert b.rmse < 1e-6


def test_fit_ssvi_slices_beats_the_shared_shape_on_a_synthetic_surface():
    k, T, iv = _synthetic_surface()
    shared = fit_ssvi(k, T, iv, n_starts=3)
    slices = fit_ssvi_slices(k, T, iv, n_starts=3)
    assert len(slices) == T_EXP.size
    assert all(s["rmse"] <= shared.rmse + 1e-9 for s in slices)


def test_arbitrage_report_flags_a_backwards_term_structure():
    fit = SSVIFit(T=np.array([0.10, 0.50]), theta=np.array([0.05, 0.04]),
                  rho=0.0, eta=1.0, gamma=0.5)
    rep = arbitrage_report(fit)
    assert not rep["calendar_free"]
    assert rep["calendar_min_dw"] < 0.0


def test_arbitrage_report_passes_a_monotone_surface():
    k, T, iv = _synthetic_surface()
    rep = arbitrage_report(fit_ssvi(k, T, iv, n_starts=3))
    assert rep["butterfly_free"] and rep["calendar_free"]
    assert rep["g_min"] >= 0.0


def test_durrleman_g_is_positive_for_a_flat_smile():
    grid = np.linspace(-2.0, 2.0, 101)
    g = durrleman_g(grid, 0.04, 0.0, 0.0, 0.5)
    assert np.allclose(g, 1.0)


def test_fit_svi_slice_recovers_a_synthetic_slice():
    k = np.linspace(-0.7, 0.7, 41)
    T = np.full_like(k, 0.5)
    iv = np.sqrt(svi_w(k, 0.02, 0.08, -0.3, 0.05, 0.2) / 0.5)
    fit = fit_svi_slice(k, T, iv, n_starts=3)
    assert fit["rmse"] < 1e-6
    assert fit["butterfly_free"]


def test_svi_slice_uses_row_wise_T():
    k = np.linspace(-0.5, 0.5, 21)
    T = np.linspace(0.48, 0.52, 21)
    iv = np.sqrt(svi_w(k, 0.02, 0.08, -0.3, 0.05, 0.2) / T)
    fit = fit_svi_slice(k, T, iv, n_starts=3)
    assert fit["rmse"] < 1e-6
    assert fit["T"] == pytest.approx(float(np.median(T)))


def test_calendar_checks_agree_on_ordered_slices():
    k, T, iv = _synthetic_surface()
    svi = [fit_svi_slice(g["k"].to_numpy(), g["T"].to_numpy(), g["iv"].to_numpy(), n_starts=3)
           for _, g in pd.DataFrame({"k": k, "T": T, "iv": iv}).groupby("T")]
    ssvi = fit_ssvi_slices(k, T, iv, n_starts=3)
    for check in (svi_calendar_check(svi), ssvi_slices_calendar_check(ssvi)):
        assert check["pairs"] == T_EXP.size - 1
        assert check["violating_pairs"] == 0
        assert check["min_dw"] >= 0.0


def test_svi_g_matches_the_ssvi_form_on_a_flat_smile():
    grid = np.linspace(-1.0, 1.0, 51)
    # a = theta, b = 0 gives w(k) = theta, so g must be 1 as for a flat SSVI slice
    assert np.allclose(svi_g(grid, 0.04, 0.0, 0.0, 0.0, 0.1), 1.0)
