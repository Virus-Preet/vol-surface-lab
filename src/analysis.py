"""Every number the README quotes, recomputed from the frozen datasets.

Four sections, each writing its own artefacts under ``results/``:

``surface``  the Bybit chain snapshot: validation anchors, the three-fit ladder
             and the arbitrage diagnostics of each fit.
``density``  the risk-neutral density extracted from the fitted surface, with
             the repricing identity that proves it is the right density.
``panel``    the 90-day Deribit transaction panel: coverage, the implied
             forward, call/put consistency and the cost of crossing the spread.
``signal``   the relative-value test: cross-fitted deviations, split-half
             reliability, persistence and the multiple-testing correction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.density import (WIDE_K, lognormal_rnd, rnd_from_fit, rnd_from_variance,  # noqa: E402
                         ssvi_density_diagnostics, svi_density_diagnostics, tail_probs)
from src.signal import (BENCHMARKS, crossfit_residuals, decile_paths, fit_error,  # noqa: E402
                        insample_residuals, multiple_testing, noise_floor_by_vega,
                        persistence, prepare_panel, split_half, tradability, variant_grid)
from src.snapshot import MIN_T, calibration_panel, chain_quotes  # noqa: E402
from src.ssvi import (arbitrage_report, fit_ssvi, fit_ssvi_slices,  # noqa: E402
                      ssvi_slices_calendar_check)
from src.svi import (fit_svi_slice, svi_calendar_check, svi_d2w_dk2, svi_dw_dk,  # noqa: E402
                     svi_w)
from src.validation import (call_put_gap_by_dt, deribit_call_put_consistency,  # noqa: E402
                            deribit_forward_check, deribit_panel_iv_check, forward_routes_check,
                            snapshot_summary, taker_bounce)

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen"
RESULTS = ROOT / "results"
VOL = 100.0
K_MAX = 0.8


def _dump(name: str, obj) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=float) + "\n")


# --------------------------------------------------------------------------- #
# surface: the Bybit snapshot
# --------------------------------------------------------------------------- #
def _chain_path() -> Path:
    paths = sorted(FROZEN.glob("bybit_chain_*.parquet"))
    if not paths:
        raise FileNotFoundError("no frozen Bybit chain; run src/fetch_data.py first")
    return paths[-1]


def surface_section() -> dict:
    chain = pd.read_parquet(_chain_path())
    ladder, per_expiry, params, summary = [], [], {}, {}
    for base in sorted(chain["base"].unique()):
        quotes = chain_quotes(chain[chain["base"] == base].reset_index(drop=True), base)
        panel = calibration_panel(quotes, k_max=K_MAX)
        summary[base] = snapshot_summary(quotes, panel, k_max=K_MAX)
        k = panel["k"].to_numpy(float)
        T = panel["T"].to_numpy(float)
        iv = panel["iv"].to_numpy(float)

        surf = fit_ssvi(k, T, iv, n_starts=4)
        rep = arbitrage_report(surf)
        params[base] = {"surface": surf.as_dict(), "arbitrage": rep}
        ladder.append({"base": base, "model": "ssvi_surface", "n_params": int(surf.T.size + 3),
                       "n_expiries": int(surf.T.size), "n_obs": int(surf.n_obs),
                       "rmse_vol_pts": surf.rmse * VOL, "mae_vol_pts": surf.mae * VOL,
                       "g_min": rep["g_min"], "butterfly_free": rep["butterfly_free"],
                       "calendar_min_dw": rep["calendar_min_dw"],
                       "calendar_free": rep["calendar_free"]})
        for j, t in enumerate(surf.T):
            per_expiry.append({"base": base, "model": "ssvi_surface", "T": float(t),
                               "theta": float(surf.theta[j]),
                               "g_min": rep["g_min_per_expiry"][j],
                               "g_min_k": rep["g_min_k_per_expiry"][j]})

        ss = fit_ssvi_slices(k, T, iv, n_starts=6)
        cal = ssvi_slices_calendar_check(ss)
        ladder.append({"base": base, "model": "ssvi_slice", "n_params": 3 * len(ss),
                       "n_expiries": len(ss), "n_obs": int(sum(s["n_obs"] for s in ss)),
                       "rmse_vol_pts": float(np.sqrt(np.mean([s["rmse"] ** 2 * s["n_obs"]
                                                             for s in ss])
                                                     / np.mean([s["n_obs"] for s in ss]))) * VOL,
                       "mae_vol_pts": float(np.mean([s["mae"] for s in ss])) * VOL,
                       "g_min": float(min(s["g_min"] for s in ss)),
                       "butterfly_free": bool(all(s["butterfly_free"] for s in ss)),
                       "calendar_min_dw": cal["min_dw"], "calendar_free": cal["violating_pairs"] == 0})
        for s in ss:
            per_expiry.append({"base": base, "model": "ssvi_slice", "T": s["T"],
                               "theta": s["theta"], "g_min": s["g_min"], "g_min_k": s["g_min_k"]})

        svi = [fit_svi_slice(k[T == t], T[T == t], iv[T == t], n_starts=6, seed=20261226 + j)
               for j, t in enumerate(np.unique(T))]
        cal = svi_calendar_check(svi)
        ladder.append({"base": base, "model": "svi_slice", "n_params": 5 * len(svi),
                       "n_expiries": len(svi), "n_obs": int(sum(s["n_obs"] for s in svi)),
                       "rmse_vol_pts": float(np.sqrt(np.mean([s["rmse"] ** 2 * s["n_obs"]
                                                             for s in svi])
                                                     / np.mean([s["n_obs"] for s in svi]))) * VOL,
                       "mae_vol_pts": float(np.mean([s["mae"] for s in svi])) * VOL,
                       "g_min": float(min(s["g_min"] for s in svi)),
                       "butterfly_free": bool(all(s["butterfly_free"] for s in svi)),
                       "calendar_min_dw": cal["min_dw"], "calendar_free": cal["violating_pairs"] == 0})
        for s in svi:
            per_expiry.append({"base": base, "model": "svi_slice", "T": s["T"],
                               "theta": float("nan"), "g_min": s["g_min"], "g_min_k": s["g_min_k"]})
        params[base]["ssvi_slices"] = ss
        params[base]["svi_slices"] = svi

    pd.DataFrame(ladder).to_csv(RESULTS / "surface_fit.csv", index=False)
    pd.DataFrame(per_expiry).to_csv(RESULTS / "arbitrage_per_expiry.csv", index=False)
    _dump("surface_params.json", params)
    _dump("snapshot_validation.json", summary)
    return {"ladder": ladder, "validation": summary}


# --------------------------------------------------------------------------- #
# density
# --------------------------------------------------------------------------- #
def density_section() -> dict:
    """Risk-neutral densities from the fitted surface and from each expiry's own
    SVI slice, with the repricing identity that proves each one is the density
    of the model it came from.

    The two are reported side by side because they answer different questions:
    the surface density is arbitrage-free by construction but inherits the
    surface's misfit of the wings, while the slice density follows the market's
    own smile and is only as arbitrage-free as the slice fit turned out to be.
    """
    chain = pd.read_parquet(_chain_path())
    rows, curves = [], []
    out = {}
    for base in sorted(chain["base"].unique()):
        quotes = chain_quotes(chain[chain["base"] == base].reset_index(drop=True), base)
        panel = calibration_panel(quotes, k_max=K_MAX)
        k = panel["k"].to_numpy(float)
        T = panel["T"].to_numpy(float)
        iv = panel["iv"].to_numpy(float)
        fit = fit_ssvi(k, T, iv, n_starts=4)
        slices = {float(t): fit_svi_slice(k[T == t], T[T == t], iv[T == t], n_starts=6,
                                           seed=20261226 + j)
                  for j, t in enumerate(np.unique(T))}
        F_by_T = panel.groupby("T")["F"].first()
        strikes_by_T = quotes.groupby("T")["K"].apply(lambda s: np.sort(s.to_numpy(float)))

        for j, t in enumerate(fit.T):
            t = float(t)
            F = float(F_by_T.loc[F_by_T.index[np.argmin(np.abs(F_by_T.index.to_numpy() - t))]])
            strikes = strikes_by_T.loc[strikes_by_T.index[
                np.argmin(np.abs(strikes_by_T.index.to_numpy() - t))]]
            strikes = strikes[(strikes > 0.5 * F) & (strikes < 2.0 * F)]
            sl = slices[float(np.unique(T)[np.argmin(np.abs(np.unique(T) - t))])]
            flat = float(np.sqrt(fit.theta_at(t) / t))
            wing = panel[panel["T"] == np.unique(T)[np.argmin(np.abs(np.unique(T) - t))]]
            k_lo, k_hi = float(wing["k"].min()), float(wing["k"].max())
            iv_lo, iv_hi = float(wing.loc[wing["k"].idxmin(), "iv"]), float(wing.loc[wing["k"].idxmax(), "iv"])

            for model, dg, rnd in (
                ("ssvi_surface", ssvi_density_diagnostics(fit, t, F, strikes),
                 lambda: rnd_from_fit(fit, t, F)),
                ("svi_slice", svi_density_diagnostics(sl, t, F, strikes),
                 lambda: _slice_rnd(sl, F)),
            ):
                K, q = rnd()
                tails = tail_probs(K, q, F, lo=0.8, hi=1.25)
                tails_flat = tail_probs(K, lognormal_rnd(F, t, flat, K), F, lo=0.8, hi=1.25)
                keep = (K > 0.4 * F) & (K < 2.5 * F)
                rows.append({"base": base, "model": model, "T": t, "F": F, "atm_iv": flat,
                             "n_strikes": int(len(strikes)), **dg,
                             "min_density_in_range": float(q[keep].min()),
                             "k_wing_lo": k_lo, "k_wing_hi": k_hi,
                             "wing_gap_lo_vol_pts": (iv_lo - float(dg_iv(model, fit, sl, t, k_lo))) * VOL,
                             "wing_gap_hi_vol_pts": (iv_hi - float(dg_iv(model, fit, sl, t, k_hi))) * VOL,
                             **{f"rnd_{key}": val for key, val in tails.items()},
                             **{f"flat_{key}": val for key, val in tails_flat.items()}})
                curves.append(pd.DataFrame({"base": base, "model": model, "T": t, "K": K[keep],
                                            "q": q[keep],
                                            "q_flat": lognormal_rnd(F, t, flat, K[keep])}))
        d = pd.DataFrame([r for r in rows if r["base"] == base])
        out[base] = {
            "n_expiries": int(fit.T.size),
            "max_rel_repricing_error": float(d["max_rel_repricing_error"].max()),
            "min_density": float(d["min_density"].min()),
            "min_density_in_range": float(d["min_density_in_range"].min()),
            "mass_range": [float(d["mass"].min()), float(d["mass"].max())],
            "max_abs_wing_gap_vol_pts": float(d[["wing_gap_lo_vol_pts",
                                                 "wing_gap_hi_vol_pts"]].abs().max().max()),
        }
    pd.DataFrame(rows).to_csv(RESULTS / "density_diagnostics.csv", index=False)
    pd.concat(curves, ignore_index=True).to_parquet(RESULTS / "density_curves.parquet", index=False)
    _dump("density_summary.json", out)
    return {"rows": rows, "summary": out}


def _slice_rnd(sl: dict, F: float):
    """Strike-space density of one fitted raw-SVI slice."""
    p = (sl["a"], sl["b"], sl["rho"], sl["m"], sl["s"])
    return rnd_from_variance(WIDE_K, svi_w(WIDE_K, *p), svi_dw_dk(WIDE_K, *p),
                             svi_d2w_dk2(WIDE_K, *p), F)


def dg_iv(model: str, fit, sl: dict, t: float, k: float) -> float:
    """The model's implied volatility at ``k`` — the curve the density came from."""
    if model == "ssvi_surface":
        return float(fit.iv(np.array([k]), t)[0])
    p = (sl["a"], sl["b"], sl["rho"], sl["m"], sl["s"])
    return float(np.sqrt(max(svi_w(np.array([k]), *p)[0], 1e-16) / t))


# --------------------------------------------------------------------------- #
# the Deribit transaction panel
# --------------------------------------------------------------------------- #
PANELS = ("daily", "snapshot")


def _panel_summary(panel: pd.DataFrame, name: str, window_hours) -> dict:
    usable = panel[(panel["T"] >= MIN_T) & (panel["k"].abs() <= K_MAX)]
    return {
        "window_hours": window_hours,
        "rows": int(len(panel)), "days": int(panel["date"].nunique()),
        "first_day": str(panel["date"].min()), "last_day": str(panel["date"].max()),
        "instruments": int(panel["instrument"].nunique()),
        "trades": int(panel["n_trades"].sum()),
        "trades_full_day": int(panel["n_trades_day"].sum()),
        "share_of_full_day_trades": float(panel["n_trades"].sum() / panel["n_trades_day"].sum()),
        "rows_per_day_median": float(panel.groupby("date").size().median()),
        "expiries_per_day_median": float(panel.groupby("date")["expiry_ms"].nunique().median()),
        "rows_in_calibration_range": int(len(usable)),
        "share_in_calibration_range": float(len(usable) / len(panel)),
        "share_rows_2plus_trades": float((panel["n_trades"] >= 2).mean()),
        "share_rows_3plus_trades": float((panel["n_trades"] >= 3).mean()),
        "median_n_trades": float(panel["n_trades"].median()),
        "T_quantiles": {str(q): float(usable["T"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "abs_k_quantiles": {str(q): float(usable["k"].abs().quantile(q))
                            for q in (0.5, 0.9, 0.95, 0.99)},
        "vega_usd_quantiles": {str(q): float(usable["vega_usd"].quantile(q))
                               for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "share_vega_ge_10": float((usable["vega_usd"] >= 10.0).mean()),
        "forward_check": deribit_forward_check(panel),
        "call_put": deribit_call_put_consistency(panel),
        "panel_iv_vs_theirs": deribit_panel_iv_check(panel),
        "taker_bounce": taker_bounce(panel),
        "F_over_index_by_maturity": {
            f"{lo:g}-{hi:g}d": float(sub["F_over_index"].median())
            for lo, hi, sub in _maturity_buckets(panel)},
    }


def panel_section() -> dict:
    """The 90-day transaction panel: coverage, the forward, consistency and cost.

    Two panels are built from the same trades.  The daily one uses every trade
    of the day; the snapshot one only the trades within two hours of the day's
    volume-weighted trade time, so every row of a day describes (nearly) the
    same market state.  The gap between the two is the cost of averaging a
    moving market, and it is reported rather than hidden.
    """
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    out = {
        "trade_iv_check": manifest["deribit_BTC_trade_iv_check"],
        "intraday_drift": manifest["deribit_BTC_intraday_drift"],
        "forward_routes": forward_routes_check(pd.read_parquet(FROZEN / "deribit_btc_forwards.parquet")),
        "panels": {},
    }
    noise, gaps, curves = [], [], []
    for name in PANELS:
        panel = pd.read_parquet(FROZEN / f"deribit_btc_{name}.parquet")
        window = manifest[f"deribit_BTC_{name}"]["window_hours"]
        out["panels"][name] = _panel_summary(panel, name, window)

        nf = noise_floor_by_vega(prepare_panel(panel, measure="iv", min_trades=1))
        nf.insert(0, "panel", name)
        noise.append(nf)

        gap = call_put_gap_by_dt(panel)
        gap.insert(0, "panel", name)
        gaps.append(gap)

        fwd = (panel.groupby(["date", "expiry_ms"], as_index=False)
                    .agg(T=("T", "median"), F=("F", "first"), index=("index_vwap", "mean"),
                         forward_n=("forward_n", "first"), n_rows=("T", "size")))
        fwd["F_over_index"] = fwd["F"] / fwd["index"]
        fwd.insert(0, "panel", name)
        curves.append(fwd)

    pd.concat(noise, ignore_index=True).to_csv(RESULTS / "noise_floor.csv", index=False)
    pd.concat(gaps, ignore_index=True).to_csv(RESULTS / "call_put_gap_by_dt.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(RESULTS / "forward_curve.csv", index=False)
    _dump("trade_panel_summary.json", out)
    return out


def _maturity_buckets(panel: pd.DataFrame):
    edges = [(0, 7), (7, 30), (30, 90), (90, 180), (180, 400)]
    for lo, hi in edges:
        sub = panel[(panel["T"] * 365.25 >= lo) & (panel["T"] * 365.25 < hi)]
        if len(sub):
            yield lo, hi, sub


# --------------------------------------------------------------------------- #
# signal
# --------------------------------------------------------------------------- #
MIN_VEGA_USD = 10.0
HEADLINE = {"benchmark": "ssvi_surface", "measure": "iv", "min_trades": 1, "horizon": 1}
VEGA_FLOORS = (0.0, 3.0, 10.0, 30.0)
PHI_NOTE = ("phi_corrected divides the observed slope by the split-half reliability, which is "
            "the textbook correction for a white measurement error in both legs of the "
            "regression; it assumes the true deviation is AR(1) and that the noise of one day "
            "is independent of the next")


def _corrected_phi(phi: float, reliability: float) -> float:
    if not (np.isfinite(phi) and np.isfinite(reliability)) or reliability <= 0.0:
        return float("nan")
    return float(phi / reliability)


def signal_section(n_jobs: int = 10) -> dict:
    """The relative-value test on the synchronous snapshot panel.

    ``MIN_VEGA_USD`` is fixed before any persistence number is computed: it is
    the vega at which the split-half noise floor drops below one vol point (see
    ``results/noise_floor.csv``), and the sensitivity of the headline variant
    to that choice is reported alongside.
    """
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    panel = pd.read_parquet(FROZEN / "deribit_btc_snapshot.parquet")
    frame = prepare_panel(panel, measure=HEADLINE["measure"], min_trades=HEADLINE["min_trades"],
                          min_vega_usd=MIN_VEGA_USD)
    cost = taker_bounce(frame)["round_trip_vol_pts"]

    rows = []
    headline_resid = None
    for benchmark in BENCHMARKS:
        oof = crossfit_residuals(frame, benchmark, n_jobs=n_jobs)
        ins = insample_residuals(frame, benchmark, n_jobs=n_jobs)
        split = split_half(frame, benchmark, n_jobs=n_jobs)
        trad = tradability(oof, split, cost)
        pers = persistence(oof, horizon=HEADLINE["horizon"])
        rows.append({"benchmark": benchmark, **{f"oof_{k}": v for k, v in fit_error(oof).items()},
                     **{f"insample_{k}": v for k, v in fit_error(ins).items()},
                     **split, **trad,
                     **{k: v for k, v in pers.items() if k != "slopes"},
                     "phi_corrected": _corrected_phi(pers["phi"], split.get("reliability"))})
        if benchmark == HEADLINE["benchmark"]:
            headline_resid = oof
            pers["slopes"].to_csv(RESULTS / "signal_persistence.csv", index=False)
            decile_paths(oof).to_csv(RESULTS / "signal_deciles.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "signal_benchmarks.csv", index=False)

    grid, matrix = variant_grid(panel, min_vega_usd=MIN_VEGA_USD, n_jobs=n_jobs)
    grid, joint = multiple_testing(grid, matrix)
    grid.to_csv(RESULTS / "signal_grid.csv", index=False)

    sens = []
    for floor in VEGA_FLOORS:
        f = prepare_panel(panel, measure=HEADLINE["measure"], min_trades=HEADLINE["min_trades"],
                          min_vega_usd=floor)
        oof = crossfit_residuals(f, HEADLINE["benchmark"], n_jobs=n_jobs)
        split = split_half(f, HEADLINE["benchmark"], n_jobs=n_jobs)
        pers = persistence(oof, horizon=HEADLINE["horizon"])
        own = taker_bounce(f)["round_trip_vol_pts"]
        sens.append({"panel": "snapshot", "min_vega_usd": floor, "rows": int(len(f)),
                     "cost_round_trip_vol_pts": own,
                     **fit_error(oof), **split, **tradability(oof, split, own),
                     **{k: v for k, v in pers.items() if k != "slopes"},
                     "phi_corrected": _corrected_phi(pers["phi"], split.get("reliability"))})
    daily = pd.read_parquet(FROZEN / "deribit_btc_daily.parquet")
    f = prepare_panel(daily, measure=HEADLINE["measure"], min_trades=HEADLINE["min_trades"],
                      min_vega_usd=MIN_VEGA_USD)
    oof = crossfit_residuals(f, HEADLINE["benchmark"], n_jobs=n_jobs)
    split = split_half(f, HEADLINE["benchmark"], n_jobs=n_jobs)
    pers = persistence(oof, horizon=HEADLINE["horizon"])
    own = taker_bounce(f)["round_trip_vol_pts"]
    sens.append({"panel": "daily", "min_vega_usd": MIN_VEGA_USD, "rows": int(len(f)),
                 "cost_round_trip_vol_pts": own,
                 **fit_error(oof), **split, **tradability(oof, split, own),
                 **{k: v for k, v in pers.items() if k != "slopes"},
                 "phi_corrected": _corrected_phi(pers["phi"], split.get("reliability"))})
    pd.DataFrame(sens).to_csv(RESULTS / "signal_sensitivity.csv", index=False)

    summary = {
        "frame": {"rows": int(len(frame)), "days": int(frame["date"].nunique()),
                  "groups": int(frame["group"].nunique()), "min_vega_usd": MIN_VEGA_USD,
                  "cost_round_trip_vol_pts": cost},
        "headline": HEADLINE,
        "benchmarks": rows,
        "joint": joint,
        "grid_rows": int(len(grid)),
        "sensitivity": sens,
        "window": manifest["deribit_BTC_window"],
        "notes": {"phi_corrected": PHI_NOTE},
    }
    _dump("signal_summary.json", summary)
    return summary


SECTIONS = {"surface": surface_section, "density": density_section, "panel": panel_section,
            "signal": signal_section}


def main(only: list[str] | None = None) -> None:
    names = only or list(SECTIONS)
    summary = {}
    for name in names:
        print(f"[{name}]", flush=True)
        summary[name] = SECTIONS[name]()
    if len(names) == len(SECTIONS):
        _dump("summary.json", summary)
    print(json.dumps({k: (v if not isinstance(v, dict) else list(v)) for k, v in summary.items()},
                     indent=2, default=float)[:2000])


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in SECTIONS] or None)
