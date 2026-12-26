import numpy as np
import pandas as pd
import pytest

from src.signal import (assign_folds, crossfit_residuals, daily_slopes, decile_paths,
                        fit_error, insample_residuals, noise_floor_by_vega, persistence,
                        predict_benchmark, prepare_panel, residual_pairs, split_half,
                        tradability)


def _frame(n_days: int = 3, n_k: int = 21) -> pd.DataFrame:
    """One expiry per day with a flat 0.5 smile, the simplest surface a fit can match."""
    rows = []
    for d in range(n_days):
        date = f"2026-01-{d + 1:02d}"
        for i, k in enumerate(np.linspace(-0.5, 0.5, n_k)):
            rows.append({"date": date, "instrument": f"X-{i}", "group": f"{date}|2026-06-26",
                         "k": float(k), "T": 0.5, "y": 0.5, "y_even": 0.5, "y_odd": 0.5,
                         "n_trades": 2})
    return pd.DataFrame(rows)


def test_assign_folds_is_reproducible_and_balanced():
    frame = _frame(n_days=4, n_k=25)
    a = assign_folds(frame, n_folds=5, seed=1)
    b = assign_folds(frame, n_folds=5, seed=1)
    c = assign_folds(frame, n_folds=5, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert set(np.unique(a)) == {0, 1, 2, 3, 4}
    counts = pd.Series(a).value_counts()
    assert counts.max() - counts.min() <= 1


def test_every_benchmark_reproduces_a_flat_smile():
    frame = _frame()
    for benchmark in ("ssvi_surface", "ssvi_slice", "svi_slice"):
        pred = predict_benchmark(frame, frame, benchmark, n_starts=2)
        assert np.allclose(pred, 0.5, atol=1e-4)


def test_crossfitting_keeps_an_outlier_out_of_its_own_benchmark():
    frame = _frame(n_days=1, n_k=21)
    frame.loc[10, "y"] = 1.0
    oof = crossfit_residuals(frame, "svi_slice", n_folds=5, seed=3, n_starts=2)
    ins = insample_residuals(frame, "svi_slice", n_starts=2)
    assert oof.loc[10, "resid"] == pytest.approx(0.5, abs=0.05)
    assert ins.loc[10, "resid"] < oof.loc[10, "resid"]


def test_residual_pairs_uses_an_exact_calendar_horizon():
    rows = []
    for d, date in enumerate(["2026-01-01", "2026-01-02", "2026-01-03"]):
        for inst in ("A", "B"):
            rows.append({"date": date, "instrument": inst, "resid": 0.01 * (d + 1)})
    frame = pd.DataFrame(rows)
    assert len(residual_pairs(frame, 1)) == 4
    assert len(residual_pairs(frame, 2)) == 2
    assert len(residual_pairs(frame, 3)) == 0
    pairs = residual_pairs(frame, 1)
    assert pairs.loc[pairs["day0"] == pairs["day0"].min(), "r1"].iloc[0] == pytest.approx(0.02)


def test_daily_slopes_recovers_a_known_slope():
    rng = np.random.default_rng(4)
    rows = []
    for day0 in range(5):
        for i in range(40):
            r0 = rng.normal(0.0, 0.02)
            rows.append({"instrument": f"C{i}", "day0": day0, "day1": day0 + 1,
                         "r0": r0, "r1": 0.5 * r0 + rng.normal(0.0, 1e-4)})
    slopes = daily_slopes(pd.DataFrame(rows))
    assert len(slopes) == 5
    assert slopes["slope"].mean() == pytest.approx(0.5, abs=0.01)


def _ar1_panel(phi: float, n_days: int = 40, n_inst: int = 60, seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    resid = rng.normal(0.0, 0.01, n_inst)
    for d in range(n_days):
        date = (pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)).date().isoformat()
        resid = phi * resid + rng.normal(0.0, 0.01, n_inst)
        for i in range(n_inst):
            rows.append({"date": date, "instrument": f"C{i}", "resid": float(resid[i])})
    return pd.DataFrame(rows)


def test_persistence_recovers_an_ar1_coefficient():
    res = persistence(_ar1_panel(0.4), horizon=1)
    assert res["phi"] == pytest.approx(0.4, abs=0.08)
    assert res["t_nw"] > 3.0
    assert res["n_days"] == 39


def test_persistence_of_iid_noise_is_near_zero():
    res = persistence(_ar1_panel(0.0), horizon=1)
    assert abs(res["phi"]) < 0.08
    assert abs(res["t_nw"]) < 3.0


def test_split_half_measures_the_signal_share():
    rng = np.random.default_rng(21)
    n = 40
    k = np.linspace(-0.5, 0.5, n)
    signal = rng.normal(0.0, 0.01, n)
    frame = pd.DataFrame({
        "date": "2026-01-01", "group": "2026-01-01|2026-06-26",
        "instrument": [f"X-{i}" for i in range(n)],
        "k": k, "T": 0.5,
        "y": 0.5 + signal,
        "y_even": 0.5 + signal + rng.normal(0.0, 0.005, n),
        "y_odd": 0.5 + signal + rng.normal(0.0, 0.005, n),
        "n_trades": 4,
    })
    out = split_half(frame, "svi_slice", n_starts=2)
    assert out["n"] == n
    assert 0.6 < out["rho_split"] < 0.95
    assert out["reliability"] > out["rho_split"]


def test_tradability_routes_agree_when_the_inputs_are_coherent():
    frame = pd.DataFrame({"resid": np.concatenate([np.full(50, 0.02), np.full(50, -0.02)])})
    var_obs = float(np.var(frame["resid"] * 100.0, ddof=1))
    split = {"reliability": 0.25, "sd_meas_vol_pts": float(np.sqrt(0.75 * var_obs))}
    out = tradability(frame, split, round_trip_vol_pts=0.7)
    assert out["sd_obs_vol_pts"] == pytest.approx(np.sqrt(var_obs), rel=1e-9)
    assert out["sd_true_vol_pts"] == pytest.approx(0.5 * np.sqrt(var_obs), rel=1e-9)
    assert out["sd_true_alt_vol_pts"] == pytest.approx(out["sd_true_vol_pts"], rel=1e-9)
    assert out["sd_true_over_cost"] == pytest.approx(out["sd_true_vol_pts"] / 0.7, rel=1e-9)


def test_prepare_panel_applies_the_filters():
    panel = pd.DataFrame({
        "date": ["2026-01-01"] * 4, "expiry_ms": [1] * 4,
        "instrument": ["A", "B", "C", "D"], "T": [0.5, 0.001, 0.5, 0.5],
        "k": [0.1, 0.1, 1.2, 0.1], "n_trades": [3, 3, 3, 1],
        "iv": [0.5, 0.5, 0.5, 0.5], "iv_even": [0.5] * 4, "iv_odd": [0.5] * 4,
        "iv_their_vwap": [0.6] * 4, "iv_their_even": [0.6] * 4, "iv_their_odd": [0.6] * 4,
    })
    out = prepare_panel(panel, measure="iv", min_trades=2)
    assert list(out["instrument"]) == ["A"]
    assert out["y"].iloc[0] == pytest.approx(0.5)
    assert out["group"].iloc[0] == "2026-01-01|1"
    other = prepare_panel(panel, measure="iv_their", min_trades=1)
    assert other["y"].iloc[0] == pytest.approx(0.6)


def test_fit_error_reports_vol_points():
    frame = pd.DataFrame({"resid": [0.01, -0.01, 0.0, 0.02]})
    out = fit_error(frame)
    assert out["n"] == 4
    assert out["rmse_vol_pts"] == pytest.approx(np.sqrt(np.mean([1.0, 1.0, 0.0, 4.0])), rel=1e-9)
    assert out["share_scored"] == pytest.approx(1.0)


def test_noise_floor_is_half_the_spread_of_the_two_halves():
    half_diff = np.linspace(-0.01, 0.01, 40)
    frame = pd.DataFrame({
        "vega_usd": np.full(40, 20.0), "T": np.full(40, 0.2),
        "y_even": 0.5 + half_diff / 2.0, "y_odd": 0.5 - half_diff / 2.0,
    })
    out = noise_floor_by_vega(frame).set_index(["by", "bucket"])
    row = out.loc[("vega_bucket", "(10.0, 30.0]")]
    assert row["n_halves"] == 40
    assert row["sd_meas_vol_pts"] == pytest.approx(np.std(half_diff, ddof=1) * 100.0 / 2.0)
    assert row["sd_meas_robust_vol_pts"] > 0.0
    empty = out.loc[("vega_bucket", "(100.0, inf]")]
    assert empty["rows"] == 0
    assert np.isnan(empty["sd_meas_vol_pts"])


def test_decile_paths_halve_a_deviation_that_halves_every_day():
    c = np.linspace(-0.02, 0.02, 20)
    rows = []
    for day in range(2):
        date = (pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)).date().isoformat()
        for i, ci in enumerate(c):
            rows.append({"date": date, "instrument": f"C{i}", "resid": float(ci * 0.5 ** day)})
    for i in range(3):          # too thin to be a day of its own
        rows.append({"date": "2026-01-03", "instrument": f"C{i}", "resid": 0.0})
    out = decile_paths(pd.DataFrame(rows), horizons=(1,), min_rows=10)
    assert len(out) == 10
    assert out["n_pairs"].sum() == 20
    assert np.allclose(out["mean_r1_vol_pts"], 0.5 * out["mean_r0_vol_pts"])
    assert out.sort_values("bin")["mean_r0_vol_pts"].iloc[0] < 0 < out.sort_values("bin")[
        "mean_r0_vol_pts"].iloc[-1]


def test_prepare_panel_screens_on_vega_and_says_so_when_it_cannot():
    panel = pd.DataFrame({
        "date": ["2026-01-01"] * 3, "expiry_ms": [1] * 3,
        "instrument": ["A", "B", "C"], "T": [0.5] * 3, "k": [0.1] * 3,
        "n_trades": [3] * 3, "vega_usd": [50.0, 5.0, 0.5],
        "iv": [0.5] * 3, "iv_even": [0.5] * 3, "iv_odd": [0.5] * 3,
        "iv_their_vwap": [0.6] * 3, "iv_their_even": [0.6] * 3, "iv_their_odd": [0.6] * 3,
    })
    assert list(prepare_panel(panel, min_vega_usd=10.0)["instrument"]) == ["A"]
    assert len(prepare_panel(panel, min_vega_usd=0.0)) == 3
    with pytest.raises(KeyError):
        prepare_panel(panel.drop(columns=["vega_usd"]), min_vega_usd=10.0)


def test_parallel_and_serial_crossfits_are_the_same_numbers():
    frame = _frame(n_days=3, n_k=21)
    frame["y"] = 0.5 + 0.02 * np.sin(7.0 * frame["k"].to_numpy())
    frame["y_even"] = frame["y"] + 0.001
    frame["y_odd"] = frame["y"] - 0.001
    serial = crossfit_residuals(frame, "svi_slice", n_starts=2, n_jobs=1)
    parallel = crossfit_residuals(frame, "svi_slice", n_starts=2, n_jobs=3)
    assert np.allclose(serial["resid"].to_numpy(float), parallel["resid"].to_numpy(float),
                       equal_nan=True)
    assert split_half(frame, "svi_slice", n_starts=2, n_jobs=1) == split_half(
        frame, "svi_slice", n_starts=2, n_jobs=3)
