import numpy as np
import pytest

from src.stats import (
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni,
    bootstrap_max_t,
    holm,
    newey_west_tstat,
    pvalues_two_sided,
    tstat,
)


def test_tstat_of_a_known_mean():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert tstat(x) == pytest.approx(x.mean() / (x.std(ddof=1) / np.sqrt(5)))


def test_tstat_is_nan_without_variation():
    assert np.isnan(tstat(np.array([2.0, 2.0, 2.0])))


def test_newey_west_shrinks_a_tstat_under_autocorrelation():
    rng = np.random.default_rng(11)
    e = rng.normal(size=400)
    x = np.empty(400)
    for i in range(1, 400):
        x[i] = 0.8 * x[i - 1] + e[i]
    x = x + 0.5
    assert abs(newey_west_tstat(x, lags=6)) < abs(tstat(x))


def test_benjamini_hochberg_matches_the_step_up_definition():
    p = np.array([0.001, 0.01, 0.04, 0.20, 0.50])
    q = benjamini_hochberg(p)
    assert q[0] == pytest.approx(0.001 * 5 / 1)
    assert np.all(np.diff(q) >= -1e-12)


def test_corrections_are_ordered_and_bounded():
    p = np.array([0.002, 0.02, 0.03, 0.30, 0.80])
    bh, by, ho, bo = (benjamini_hochberg(p), benjamini_yekutieli(p), holm(p), bonferroni(p))
    assert np.all(bo >= ho - 1e-12)
    assert np.all(by >= bh - 1e-12)
    assert np.all(bh <= 1.0) and np.all(by <= 1.0)


def test_pvalues_two_sided_symmetry():
    assert pvalues_two_sided(2.0, 30) == pytest.approx(pvalues_two_sided(-2.0, 30))
    assert pvalues_two_sided(0.0, 30) == pytest.approx(1.0)


def test_bootstrap_max_t_returns_one_p_value_per_column():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 4))
    X[:, 0] += 0.6
    out = bootstrap_max_t(X, B=400, seed=2)
    assert out["t_obs"].shape == (4,)
    assert out["p_boot"].shape == (4,)
    assert np.all((out["p_boot"] > 0.0) & (out["p_boot"] <= 1.0))
    assert out["p_boot"][0] < out["p_boot"][3]
    assert out["threshold_95"] > 0.0
