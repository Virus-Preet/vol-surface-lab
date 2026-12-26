"""The relative-value test on the Deribit transaction panel.

The question is whether a contract's distance from the fitted surface carries
information or is trade noise.  Three things make the answer honest:

* **Cross-fitting.**  Every row's deviation is measured against a surface fitted
  without that row, with the folds drawn independently inside each day, so the
  benchmark cannot absorb the noise it is then asked to explain.
* **Split-half reliability.**  The even- and odd-numbered trades of a contract
  are two noisy views of the same day.  Fitting on one half and scoring the
  other gives the share of the deviation's variance that is not trade noise —
  which bounds how persistent the deviation can possibly look.
* **A benchmark ladder.**  The same measurement against the arbitrage-free SSVI
  surface, against an SSVI slice per expiry and against a free SVI slice per
  expiry separates "the market is rich here" from "the model does not fit here".

The persistence regression itself is a plain Fama-MacBeth: one cross-sectional
slope of tomorrow's deviation on today's per contract, then a Newey-West t-stat
across days.
"""
from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as sps

from src.ssvi import fit_ssvi, fit_ssvi_slice, total_variance
from src.stats import (benjamini_hochberg, benjamini_yekutieli, bonferroni,
                       bootstrap_max_t, holm, newey_west_tstat,
                       pvalues_two_sided, tstat)
from src.svi import fit_svi_slice, svi_w

BENCHMARKS = ("ssvi_surface", "ssvi_slice", "svi_slice")
MEASURES = {"iv": ("iv", "iv_even", "iv_odd"),
            "iv_their": ("iv_their_vwap", "iv_their_even", "iv_their_odd")}
MIN_SLICE_ROWS = 8
MIN_T = 1.0 / 365.0
K_MAX = 0.8
IV_LO, IV_HI = 0.02, 5.0
VOL = 100.0
VEGA_EDGES = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0, np.inf)


def _mad_sigma(x: np.ndarray) -> float:
    """Gaussian-consistent scale from the median absolute deviation."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# --------------------------------------------------------------------------- #
# panel
# --------------------------------------------------------------------------- #
def prepare_panel(panel: pd.DataFrame, measure: str = "iv", min_t: float = MIN_T,
                  k_max: float = K_MAX, min_trades: int = 1,
                  min_vega_usd: float = 0.0) -> pd.DataFrame:
    """Rows the test can use, with the target volatility in ``y``.

    ``min_vega_usd`` is a measurement-quality screen, not a research choice: a
    contract with almost no vega turns a few dollars of price noise into tens of
    vol points, and :func:`noise_floor_by_vega` measures how fast.  It is kept
    as an argument so the screen can be varied and its effect reported.
    """
    y, y_even, y_odd = MEASURES[measure]
    d = panel[(panel["T"] >= min_t) & (panel["k"].abs() <= k_max)
              & (panel["n_trades"] >= min_trades)].copy()
    if min_vega_usd > 0.0:
        if "vega_usd" not in d.columns:
            raise KeyError("min_vega_usd needs the panel's vega_usd column")
        d = d[d["vega_usd"] >= min_vega_usd]
    d["y"] = d[y].astype(float)
    d["y_even"] = d[y_even].astype(float)
    d["y_odd"] = d[y_odd].astype(float)
    d = d[d["y"].notna() & (d["y"] > IV_LO) & (d["y"] < IV_HI)]
    d["group"] = d["date"].astype(str) + "|" + d["expiry_ms"].astype(str)
    return d.reset_index(drop=True)


def noise_floor_by_vega(frame: pd.DataFrame, edges=VEGA_EDGES) -> pd.DataFrame:
    """Measurement noise of a contract-day's volatility, by vega and by maturity.

    The even- and odd-numbered trades of a contract are two independent views of
    the same day, so the spread between them is pure measurement noise.  Its
    standard deviation overstates the typical error when the distribution has a
    few very large values — which it does at small vega — so the median-based
    scale is reported next to it.
    """
    rows = []
    d = frame.copy()
    d["vega_bucket"] = pd.cut(d["vega_usd"], list(edges))
    d["T_bucket"] = pd.cut(d["T"] * 365.25, [0, 7, 30, 90, 180, 400])
    for by in ("vega_bucket", "T_bucket"):
        for bucket, sub in d.groupby(by, observed=False):
            h = (sub["y_even"] - sub["y_odd"]).dropna().to_numpy(float) * VOL
            rows.append({
                "by": by, "bucket": str(bucket), "rows": int(len(sub)),
                "share_rows": float(len(sub) / len(d)) if len(d) else float("nan"),
                "median_vega_usd": float(sub["vega_usd"].median()) if len(sub) else float("nan"),
                "median_T_days": float(sub["T"].median() * 365.25) if len(sub) else float("nan"),
                "n_halves": int(h.size),
                "sd_half_diff_vol_pts": float(h.std(ddof=1)) if h.size > 1 else float("nan"),
                "mad_sigma_half_diff_vol_pts": _mad_sigma(h),
                "sd_meas_vol_pts": float(h.std(ddof=1) / 2.0) if h.size > 1 else float("nan"),
                "sd_meas_robust_vol_pts": _mad_sigma(h) / 2.0,
            })
    return pd.DataFrame(rows)


def _positions(frame: pd.DataFrame, col: str = "group") -> dict[str, np.ndarray]:
    out: dict[str, list[int]] = {}
    for pos, g in enumerate(frame[col].to_numpy()):
        out.setdefault(g, []).append(pos)
    return {g: np.asarray(p, dtype=int) for g, p in out.items()}


# --------------------------------------------------------------------------- #
# benchmarks
# --------------------------------------------------------------------------- #
def predict_benchmark(train: pd.DataFrame, test: pd.DataFrame, benchmark: str,
                      min_rows: int = MIN_SLICE_ROWS, n_starts: int = 3) -> np.ndarray:
    """Fitted implied volatility at each ``test`` row's (k, T), from a fit on ``train``.

    A surface is a snapshot object, so the SSVI surface is fitted once per
    ``date``; the slice benchmarks are fitted per ``date|expiry`` group, which is
    what ``group`` already encodes.
    """
    k = test["k"].to_numpy(float)
    T = test["T"].to_numpy(float)
    out = np.full(len(test), np.nan)
    tk = train["k"].to_numpy(float)
    tT = train["T"].to_numpy(float)
    ty = train["y"].to_numpy(float)
    tg = train["group"].to_numpy()

    if benchmark == "ssvi_surface":
        train_dates = _positions(train, "date")
        for date, pos in _positions(test, "date").items():
            tr = train_dates.get(date)
            if tr is None or tr.size < min_rows:
                continue
            fit = fit_ssvi(tk[tr], tT[tr], ty[tr], group=tg[tr], n_starts=n_starts)
            out[pos] = np.asarray(fit.iv(k[pos], T[pos]), dtype=float)
        return out

    train_pos = _positions(train)
    for g, pos in _positions(test).items():
        tr = train_pos.get(g)
        if tr is None or tr.size < min_rows:
            continue
        if benchmark == "ssvi_slice":
            s = fit_ssvi_slice(tk[tr], tT[tr], ty[tr], n_starts=n_starts)
            w = total_variance(k[pos], s["theta"], s["rho"], s["eta"], s["gamma"])
        elif benchmark == "svi_slice":
            s = fit_svi_slice(tk[tr], tT[tr], ty[tr], n_starts=n_starts)
            w = svi_w(k[pos], s["a"], s["b"], s["rho"], s["m"], s["s"])
        else:
            raise ValueError(f"unknown benchmark {benchmark!r}")
        out[pos] = np.sqrt(np.maximum(w, 1e-16) / T[pos])
    return out


def assign_folds(frame: pd.DataFrame, n_folds: int = 5, seed: int = 20261226) -> np.ndarray:
    """Fold label per row, drawn independently inside each date.

    Independent per date is what makes the fit errors of two different days
    independent, which is what the persistence regression needs.
    """
    folds = np.empty(len(frame), dtype=int)
    dates = frame["date"].to_numpy()
    for date in np.unique(dates):
        pos = np.flatnonzero(dates == date)
        rng = np.random.default_rng(zlib.crc32(f"{date}|{seed}".encode()))
        folds[pos] = rng.permutation(pos.size) % n_folds
    return folds


def _map_dates(func, parts: list, n_jobs: int) -> list:
    """Run ``func`` over per-date work items, in processes when ``n_jobs > 1``.

    Every step of this module is independent across dates — the folds are seeded
    per date — so the parallel and the serial answer are the same numbers.
    """
    if n_jobs <= 1:
        return [func(p) for p in parts]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(func, parts))


def _crossfit_one_date(args) -> np.ndarray:
    sub, benchmark, n_folds, seed, n_starts = args
    folds = assign_folds(sub, n_folds, seed)
    fitted = np.full(len(sub), np.nan)
    for j in range(n_folds):
        m = folds == j
        if not m.any() or m.all():
            continue
        fitted[m] = predict_benchmark(sub[~m], sub[m], benchmark, n_starts=n_starts)
    return fitted


def crossfit_residuals(frame: pd.DataFrame, benchmark: str, n_folds: int = 5,
                       seed: int = 20261226, n_starts: int = 3,
                       n_jobs: int = 1) -> pd.DataFrame:
    """Out-of-fold deviation of every row from a surface fitted without it."""
    positions = _positions(frame, "date")
    parts = [(frame.iloc[pos], benchmark, n_folds, seed, n_starts) for pos in positions.values()]
    fitted = np.full(len(frame), np.nan)
    for pos, f in zip(positions.values(), _map_dates(_crossfit_one_date, parts, n_jobs)):
        fitted[pos] = f
    out = frame.copy()
    out["fitted"] = fitted
    out["resid"] = out["y"] - fitted
    return out


def _insample_one_date(args) -> np.ndarray:
    sub, benchmark, n_starts = args
    return predict_benchmark(sub, sub, benchmark, n_starts=n_starts)


def insample_residuals(frame: pd.DataFrame, benchmark: str, n_starts: int = 3,
                       n_jobs: int = 1) -> pd.DataFrame:
    """Deviation from a surface fitted on every row, itself included."""
    positions = _positions(frame, "date")
    parts = [(frame.iloc[pos], benchmark, n_starts) for pos in positions.values()]
    fitted = np.full(len(frame), np.nan)
    for pos, f in zip(positions.values(), _map_dates(_insample_one_date, parts, n_jobs)):
        fitted[pos] = f
    out = frame.copy()
    out["fitted"] = fitted
    out["resid"] = out["y"] - fitted
    return out


def fit_error(resid_frame: pd.DataFrame) -> dict:
    """How well the benchmark reproduces the transaction prices it is scored on.

    Reported with both a root-mean-square and a median-based scale: the
    deviations of a transaction panel have a few very large values (a contract
    with almost no vega, or a price that sits outside the invertible range), and
    a single one of those moves the root-mean-square by more than the whole
    typical error.
    """
    r = resid_frame["resid"].dropna().to_numpy(float) * VOL
    if r.size == 0:
        return {"n": 0, "rmse_vol_pts": float("nan"), "mae_vol_pts": float("nan"),
                "median_abs_vol_pts": float("nan"), "mad_sigma_vol_pts": float("nan"),
                "p95_abs_vol_pts": float("nan"), "p99_abs_vol_pts": float("nan"),
                "share_scored": 0.0}
    a = np.abs(r)
    return {"n": int(r.size), "rmse_vol_pts": float(np.sqrt(np.mean(r * r))),
            "mae_vol_pts": float(np.mean(a)), "median_abs_vol_pts": float(np.median(a)),
            "mad_sigma_vol_pts": _mad_sigma(r),
            "p95_abs_vol_pts": float(np.quantile(a, 0.95)),
            "p99_abs_vol_pts": float(np.quantile(a, 0.99)),
            "share_scored": float(r.size / len(resid_frame))}


# --------------------------------------------------------------------------- #
# split-half reliability
# --------------------------------------------------------------------------- #
def _split_half_one_date(args):
    sub, benchmark, n_starts = args
    even = sub[sub["y_even"].notna()].copy()
    even["y"] = even["y_even"]
    odd = sub[sub["y_odd"].notna()].copy()
    odd["y"] = odd["y_odd"]
    if len(even) < MIN_SLICE_ROWS or len(odd) < MIN_SLICE_ROWS:
        return np.full(len(sub), np.nan), np.full(len(sub), np.nan)
    pred_from_even = predict_benchmark(even, sub, benchmark, n_starts=n_starts)
    pred_from_odd = predict_benchmark(odd, sub, benchmark, n_starts=n_starts)
    r_odd = sub["y_odd"].to_numpy(float) - pred_from_even
    r_even = sub["y_even"].to_numpy(float) - pred_from_odd
    return r_even, r_odd


def split_half(frame: pd.DataFrame, benchmark: str, n_starts: int = 3,
               n_jobs: int = 1) -> dict:
    """Reliability of a contract-day's deviation, from its two halves of trades.

    The surface is fitted on the even-numbered trades and scored on the
    odd-numbered ones, and the other way round, so neither half's noise sits
    inside its own benchmark.  ``rho_split`` is the correlation of the two
    halves' deviations; the Spearman-Brown correction turns it into the
    reliability of the full-day deviation.  Fits are done inside each date and
    the deviations pooled.  The rank correlation is reported next to the
    Pearson one because a handful of very large deviations would otherwise
    carry the whole number.
    """
    positions = _positions(frame, "date")
    parts = [(frame.iloc[pos], benchmark, n_starts) for pos in positions.values()]
    r_even = np.full(len(frame), np.nan)
    r_odd = np.full(len(frame), np.nan)
    for pos, (re_, ro_) in zip(positions.values(), _map_dates(_split_half_one_date, parts, n_jobs)):
        r_even[pos] = re_
        r_odd[pos] = ro_
    ok = np.isfinite(r_even) & np.isfinite(r_odd)
    if ok.sum() < 30:
        return {"n": int(ok.sum()), "rho_split": float("nan"), "reliability": float("nan"),
                "rho_split_spearman": float("nan"), "reliability_spearman": float("nan"),
                "sd_half_diff_vol_pts": float("nan"), "sd_meas_vol_pts": float("nan"),
                "sd_meas_robust_vol_pts": float("nan")}
    a, b = r_even[ok], r_odd[ok]
    rho = float(np.corrcoef(a, b)[0, 1])
    rho_s = float(sps.spearmanr(a, b).statistic)
    half_diff = (frame["y_even"].to_numpy(float) - frame["y_odd"].to_numpy(float))[ok] * VOL
    sd_half_diff = float(np.std(half_diff, ddof=1))
    return {
        "n": int(ok.sum()),
        "rho_split": rho,
        "reliability": float(2.0 * rho / (1.0 + rho)) if rho > -1.0 else float("nan"),
        "rho_split_spearman": rho_s,
        "reliability_spearman": float(2.0 * rho_s / (1.0 + rho_s)) if rho_s > -1.0 else float("nan"),
        "sd_half_diff_vol_pts": sd_half_diff,
        # the full-day volatility is the volume-weighted average of the two halves
        "sd_meas_vol_pts": float(sd_half_diff / 2.0),
        "sd_meas_robust_vol_pts": float(_mad_sigma(half_diff) / 2.0),
    }


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def residual_pairs(resid_frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Contract-day deviations that have a partner exactly ``horizon`` days later."""
    d = resid_frame[["date", "instrument", "resid"]].dropna().copy()
    d["day"] = (pd.to_datetime(d["date"]) - pd.Timestamp("1970-01-01")).dt.days
    a = d[["instrument", "day", "resid"]].rename(columns={"day": "day0", "resid": "r0"})
    b = d[["instrument", "day", "resid"]].rename(columns={"day": "day1", "resid": "r1"})
    a = a.assign(day1=a["day0"] + horizon)
    return a.merge(b, on=["instrument", "day1"], how="inner")


def daily_slopes(pairs: pd.DataFrame, min_pairs: int = 20) -> pd.DataFrame:
    """One cross-sectional slope of the later deviation on the earlier one, per day.

    ``corr`` is the Pearson correlation of the same two columns and
    ``rank_corr`` its Spearman version, which is the persistence question asked
    without the scale of the largest deviations.
    """
    rows = []
    for day0, g in pairs.groupby("day0"):
        if len(g) < min_pairs:
            continue
        x = g["r0"].to_numpy(float)
        y = g["r1"].to_numpy(float)
        xm, ym = x - x.mean(), y - y.mean()
        sxx, syy = float(xm @ xm), float(ym @ ym)
        if sxx <= 0.0 or syy <= 0.0:
            continue
        rows.append({"day0": int(day0), "slope": float(xm @ ym / sxx),
                     "corr": float(xm @ ym / np.sqrt(sxx * syy)),
                     "rank_corr": float(sps.spearmanr(x, y).statistic),
                     "n": int(len(g))})
    return pd.DataFrame(rows)


def pooled_slope(pairs: pd.DataFrame) -> dict:
    """Pooled OLS slope with a standard error clustered by day."""
    x = pairs["r0"].to_numpy(float)
    y = pairs["r1"].to_numpy(float)
    A = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    e = y - A @ beta
    xtx_inv = np.linalg.inv(A.T @ A)
    groups = pairs["day0"].to_numpy()
    meat = np.zeros((2, 2))
    uniq = np.unique(groups)
    for g in uniq:
        m = groups == g
        s = A[m].T @ e[m]
        meat += np.outer(s, s)
    dof = max(uniq.size - 1, 1)
    vcov = xtx_inv @ meat @ xtx_inv * (uniq.size / dof)
    se = float(np.sqrt(max(vcov[1, 1], 0.0)))
    return {"slope": float(beta[1]), "se": se,
            "t": float(beta[1] / se) if se > 0 else float("nan"),
            "n_clusters": int(uniq.size)}


def persistence(resid_frame: pd.DataFrame, horizon: int = 1, min_pairs: int = 20,
                lags: int = 5) -> dict:
    """Does a contract's deviation today predict its deviation ``horizon`` days on?

    Three cross-sectional summaries per day: the regression slope (how much of
    today's deviation comes back), its Pearson correlation and its Spearman rank
    correlation (the same question without the scale of the largest deviations).
    Each gets a Newey-West t-statistic across days, and the slope is also
    estimated pooled with a day-clustered standard error.
    """
    pairs = residual_pairs(resid_frame, horizon)
    slopes = daily_slopes(pairs, min_pairs)
    base = {"horizon": int(horizon), "n_pairs": int(len(pairs)), "n_days": int(len(slopes))}
    if len(slopes) < 5:
        return base | {"phi": float("nan"), "phi_median": float("nan"), "t_nw": float("nan"),
                       "p_nw": float("nan"), "t_plain": float("nan"),
                       "phi_pooled": float("nan"), "t_pooled": float("nan"),
                       "mean_corr": float("nan"), "t_nw_corr": float("nan"),
                       "p_nw_corr": float("nan"), "mean_rank_corr": float("nan"),
                       "t_nw_rank_corr": float("nan"), "p_nw_rank_corr": float("nan"),
                       "slopes": slopes}
    s = slopes["slope"].to_numpy(float)
    c = slopes["corr"].to_numpy(float)
    rc = slopes["rank_corr"].to_numpy(float)
    t_nw = newey_west_tstat(s, lags)
    t_nw_corr = newey_west_tstat(c, lags)
    t_nw_rank = newey_west_tstat(rc, lags)
    pooled = pooled_slope(pairs)
    return base | {
        "phi": float(s.mean()), "phi_median": float(np.median(s)),
        "t_nw": float(t_nw),
        "p_nw": float(pvalues_two_sided(t_nw, len(s) - 1)),
        "t_plain": float(tstat(s)),
        "phi_pooled": pooled["slope"], "t_pooled": pooled["t"],
        "mean_corr": float(c.mean()),
        "t_nw_corr": float(t_nw_corr),
        "p_nw_corr": float(pvalues_two_sided(t_nw_corr, len(c) - 1)),
        "mean_rank_corr": float(rc.mean()),
        "t_nw_rank_corr": float(t_nw_rank),
        "p_nw_rank_corr": float(pvalues_two_sided(t_nw_rank, len(rc) - 1)),
        "slopes": slopes,
    }


# --------------------------------------------------------------------------- #
# tradability
# --------------------------------------------------------------------------- #
def tradability(resid_frame: pd.DataFrame, split: dict, round_trip_vol_pts: float) -> dict:
    """The persistent part of the deviation against the cost of crossing the spread.

    ``sd_true`` is the standard deviation of the component of the deviation that
    is not trade noise, from the split-half reliability.  ``sd_true_alt`` is the
    same quantity from an independent route: the observed variance minus the
    measurement variance implied by the two halves.  Each has a median-based
    counterpart, because on a transaction panel a few very large deviations set
    the variance and would otherwise decide the answer on their own.
    """
    r = resid_frame["resid"].dropna().to_numpy(float) * VOL
    var_obs = float(np.var(r, ddof=1)) if r.size > 1 else float("nan")
    sd_obs = float(np.sqrt(var_obs)) if np.isfinite(var_obs) else float("nan")
    sd_obs_robust = _mad_sigma(r)
    rel = split.get("reliability", float("nan"))
    rel_s = split.get("reliability_spearman", float("nan"))
    sd_meas = split.get("sd_meas_vol_pts", float("nan"))
    sd_meas_robust = split.get("sd_meas_robust_vol_pts", float("nan"))
    sd_true = float(np.sqrt(max(rel, 0.0) * var_obs)) if np.isfinite(rel) else float("nan")
    sd_true_alt = float(np.sqrt(max(var_obs - sd_meas ** 2, 0.0))) if np.isfinite(sd_meas) else float("nan")
    sd_true_robust = (float(np.sqrt(max(rel_s, 0.0)) * sd_obs_robust)
                      if np.isfinite(rel_s) else float("nan"))
    sd_true_alt_robust = (float(np.sqrt(max(sd_obs_robust ** 2 - sd_meas_robust ** 2, 0.0)))
                          if np.isfinite(sd_meas_robust) else float("nan"))

    def over_cost(sd):
        return float(sd / round_trip_vol_pts) if round_trip_vol_pts > 0 and np.isfinite(sd) else float("nan")

    return {
        "sd_obs_vol_pts": sd_obs,
        "sd_obs_robust_vol_pts": sd_obs_robust,
        "sd_true_vol_pts": sd_true,
        "sd_true_alt_vol_pts": sd_true_alt,
        "sd_true_robust_vol_pts": sd_true_robust,
        "sd_true_alt_robust_vol_pts": sd_true_alt_robust,
        "sd_meas_vol_pts": sd_meas,
        "sd_meas_robust_vol_pts": sd_meas_robust,
        "round_trip_vol_pts": float(round_trip_vol_pts),
        "sd_true_over_cost": over_cost(sd_true),
        "sd_true_robust_over_cost": over_cost(sd_true_robust),
    }


# --------------------------------------------------------------------------- #
# variant grid
# --------------------------------------------------------------------------- #
def decile_paths(resid_frame: pd.DataFrame, horizons=(1, 2, 3, 5, 10), n_bins: int = 10,
                 min_rows: int = 40) -> pd.DataFrame:
    """Mean later deviation by decile of today's deviation.

    The persistence regression asks whether the deviation comes back; this
    shows the shape of the answer — how much of a rich or cheap decile is left
    one, two, five, ten days later — without assuming a linear relationship.
    """
    d = resid_frame[["date", "instrument", "resid"]].dropna().copy()
    d["day"] = (pd.to_datetime(d["date"]) - pd.Timestamp("1970-01-01")).dt.days
    d = d.groupby("day").filter(lambda g: len(g) >= min_rows)
    if d.empty:
        return pd.DataFrame(columns=["bin", "horizon", "n_pairs", "mean_r0_vol_pts",
                                     "mean_r1_vol_pts"])
    d["bin"] = d.groupby("day")["resid"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False))
    rows = []
    for h in horizons:
        a = d[["instrument", "day", "bin", "resid"]].rename(columns={"day": "day0", "resid": "r0"})
        b = d[["instrument", "day", "resid"]].rename(columns={"day": "day1", "resid": "r1"})
        pairs = a.assign(day1=a["day0"] + h).merge(b, on=["instrument", "day1"], how="inner")
        for b_, g in pairs.groupby("bin"):
            rows.append({"bin": int(b_), "horizon": int(h), "n_pairs": int(len(g)),
                         "mean_r0_vol_pts": float(g["r0"].mean() * VOL),
                         "mean_r1_vol_pts": float(g["r1"].mean() * VOL),
                         "median_r1_vol_pts": float(g["r1"].median() * VOL)})
    return pd.DataFrame(rows)


def variant_grid(panel: pd.DataFrame, benchmarks=BENCHMARKS, measures=("iv", "iv_their"),
                 min_trades=(1, 3), horizons=(1, 2, 3, 5, 10), n_folds: int = 5,
                 seed: int = 20261226, n_starts: int = 3, lags: int = 5,
                 min_vega_usd: float = 0.0, n_jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every combination of benchmark, volatility measure, trade filter and horizon.

    Returns the grid with each variant's persistence estimate and the matrix of
    daily slopes (days x variants) that the joint bootstrap resamples.
    """
    rows, series = [], {}
    for measure in measures:
        for min_tr in min_trades:
            frame = prepare_panel(panel, measure=measure, min_trades=min_tr,
                                  min_vega_usd=min_vega_usd)
            for benchmark in benchmarks:
                resid = crossfit_residuals(frame, benchmark, n_folds=n_folds,
                                           seed=seed, n_starts=n_starts, n_jobs=n_jobs)
                err = fit_error(resid)
                for h in horizons:
                    res = persistence(resid, horizon=h, lags=lags)
                    key = f"{benchmark}|{measure}|n>={min_tr}|h={h}"
                    rows.append({"variant": key, "benchmark": benchmark, "measure": measure,
                                 "min_trades": int(min_tr), "horizon": int(h),
                                 "min_vega_usd": float(min_vega_usd),
                                 "n_pairs": res["n_pairs"], "n_days": res["n_days"],
                                 "phi": res["phi"], "phi_median": res["phi_median"],
                                 "t_nw": res["t_nw"], "p_nw": res["p_nw"],
                                 "phi_pooled": res["phi_pooled"], "t_pooled": res["t_pooled"],
                                 "mean_corr": res["mean_corr"], "t_nw_corr": res["t_nw_corr"],
                                 "p_nw_corr": res["p_nw_corr"],
                                 "mean_rank_corr": res["mean_rank_corr"],
                                 "t_nw_rank_corr": res["t_nw_rank_corr"],
                                 "p_nw_rank_corr": res["p_nw_rank_corr"],
                                 "rmse_vol_pts": err["rmse_vol_pts"],
                                 "mae_vol_pts": err["mae_vol_pts"],
                                 "median_abs_vol_pts": err["median_abs_vol_pts"],
                                 "mad_sigma_vol_pts": err["mad_sigma_vol_pts"],
                                 "share_scored": err["share_scored"]})
                    if len(res["slopes"]):
                        series[key] = res["slopes"].set_index("day0")["slope"]
    grid = pd.DataFrame(rows)
    matrix = pd.DataFrame(series).sort_index()
    return grid, matrix


def multiple_testing(grid: pd.DataFrame, matrix: pd.DataFrame, B: int = 2000,
                     seed: int = 7, block: int = 3) -> tuple[pd.DataFrame, dict]:
    """Four corrections on the per-variant p-values plus a joint max-t bootstrap.

    The bootstrap resamples whole days, so the variants' cross-sectional
    correlation survives and the largest t-statistic in the grid is judged
    against its own null rather than against a single-test threshold.
    """
    out = grid.copy()
    p = out["p_nw"].to_numpy(float)
    out["p_bh"] = benjamini_hochberg(p)
    out["p_by"] = benjamini_yekutieli(p)
    out["p_holm"] = holm(p)
    out["p_bonf"] = bonferroni(p)
    boot = bootstrap_max_t(matrix.to_numpy(float), B=B, seed=seed, block=block, min_obs=20)
    out["t_boot"] = boot["t_obs"]
    out["p_boot"] = boot["p_boot"]
    joint = {"n_variants": int(out.shape[0]), "n_days": int(matrix.shape[0]),
             "p_max": boot["p_max"], "threshold_95": boot["threshold_95"],
             "max_t_obs": float(np.nanmax(boot["t_obs"]))}
    return out, joint
