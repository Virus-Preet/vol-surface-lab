"""Validation anchors.

Every data-quality number the README quotes is produced here from the frozen
datasets, so it can be recomputed rather than believed.  Two questions matter:
does this lab's own machinery reproduce the exchange's published numbers, and
how large is the noise floor that any signal has to clear.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.black import YEAR_MS, iv_from_price_vec
from src.symbols import parse_deribit_symbol

VOL = 100.0  # implied volatilities are reported in vol points


def _abs_stats(err: pd.Series) -> dict:
    return {"median_vol_pts": float(err.median()),
            "p95_vol_pts": float(err.quantile(0.95)),
            "max_vol_pts": float(err.max())}


def parity_table(quotes: pd.DataFrame) -> pd.DataFrame:
    """Per expiry: the forward and discount factor implied by put-call parity on
    the exchange's mark prices, against the exchange's own underlying price."""
    g = quotes.groupby("T", as_index=False).agg(
        n_quotes=("K", "size"), F=("F", "first"), df=("df", "first"),
        underlying=("underlying_price", "first"), index=("index_price", "first"))
    g["rel_diff_vs_underlying"] = g["F"] / g["underlying"] - 1.0
    return g.sort_values("T").reset_index(drop=True)


def bybit_iv_check(quotes: pd.DataFrame, min_t: float = 1.0 / 365.0,
                   k_max: float | None = None) -> dict:
    """This lab's implied volatility against the exchange's published ``markIv``.

    ``k_max`` restricts the comparison to the log-moneyness range the analysis
    actually calibrates on.  Outside it the deep wings have almost no vega, so a
    few dollars of price difference moves the inverted volatility by tens of
    vol points and the comparison stops measuring anything.
    """
    d = quotes[quotes["iv"].notna() & (quotes["T"] >= min_t)]
    if k_max is not None:
        d = d[d["k"].abs() <= k_max]
    out = {"n": int(len(d))}
    out.update(_abs_stats((d["iv"] - d["mark_iv"]).abs() * VOL))
    return out


def call_put_consistency(panel: pd.DataFrame) -> dict:
    """Spread between the call and put implied vol at the same strike and expiry."""
    s = panel.loc[panel["n_quotes"] == 2, "iv_spread"] * VOL
    out = {"n_pairs": int(s.size)}
    out.update(_abs_stats(s))
    return out


def deribit_panel_iv_check(panel: pd.DataFrame, min_t: float = 1.0 / 365.0) -> dict:
    """Inverting the day's volume-weighted premium at the volume-weighted index,
    against the volume-weighted average of the exchange's per-trade IVs."""
    d = panel[panel["iv"].notna() & panel["iv_their_vwap"].notna() & (panel["T"] >= min_t)]
    out = {"n": int(len(d))}
    out.update(_abs_stats((d["iv"] - d["iv_their_vwap"]).abs() * VOL))
    return out


def taker_bounce(panel: pd.DataFrame) -> dict:
    """How far the day's volume-weighted trade price sits from the exchange's
    mark, split by which side the takers were on.

    This is the round-trip cost of crossing the spread, expressed in vol points,
    and it is the noise floor any relative-value signal has to clear.
    """
    d = panel[panel["iv"].notna() & panel["iv_mark"].notna()].copy()
    d["dev"] = (d["iv"] - d["iv_mark"]) * VOL
    buy = d.loc[d["buy_share"] > 0.5, "dev"]
    sell = d.loc[d["buy_share"] < 0.5, "dev"]
    return {
        "n_buy_days": int(buy.size), "n_sell_days": int(sell.size),
        "buy_mean_vol_pts": float(buy.mean()), "sell_mean_vol_pts": float(sell.mean()),
        "round_trip_vol_pts": float(buy.mean() - sell.mean()),
        "median_abs_dev_vol_pts": float(d["dev"].abs().median()),
    }


def deribit_forward_check(panel: pd.DataFrame, min_pairs: int = 3,
                          max_dt_hours: float = 1.0) -> dict:
    """The forward taken from the exchange's IVs against model-free put-call parity.

    Both routes are independent: the first uses each trade's price and the
    exchange's own volatility, the second only the difference between a call and
    a put at the same strike, which is a parity identity and needs no model.

    A day's volume-weighted premium of a call and of a put are measured at two
    different moments, and ``C - P`` is only a forward if both are measured at
    the same one — so only pairs whose volume-weighted trade times are within
    ``max_dt_hours`` of each other are used.
    """
    w = panel.pivot_table(index=["date", "expiry_ms", "strike"], columns="opt_type",
                          values=["premium_vwap", "t_ref_ms"], aggfunc="mean").dropna().reset_index()
    if w.empty:
        return {"groups_compared": 0}
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["F_parity"] = w["premium_vwap_C"] - w["premium_vwap_P"] + w["strike"]
    w["dt_hours"] = (w["t_ref_ms_C"] - w["t_ref_ms_P"]).abs() / 3.6e6
    matched = w[w["dt_hours"] <= max_dt_hours]
    par = matched.groupby(["date", "expiry_ms"], as_index=False).agg(
        n_pairs=("F_parity", "size"), F_parity=("F_parity", "median"))
    g = panel.groupby(["date", "expiry_ms"], as_index=False).agg(
        F=("F", "median"), index=("index_vwap", "mean"), forward_n=("forward_n", "first"))
    g = g.merge(par, on=["date", "expiry_ms"])
    g = g[g["n_pairs"] >= min_pairs]
    if g.empty:
        return {"groups_compared": 0, "pairs_total": int(len(w)),
                "pairs_time_matched": int(len(matched))}
    diff = (g["F"] / g["index"] - g["F_parity"] / g["index"]) * 1e4
    return {
        "groups_compared": int(len(g)),
        "pairs_total": int(len(w)),
        "pairs_time_matched": int(len(matched)),
        "median_pairs": float(g["n_pairs"].median()),
        "median_diff_bps": float(diff.median()),
        "p10_diff_bps": float(diff.quantile(0.10)),
        "p90_diff_bps": float(diff.quantile(0.90)),
        "corr": float((g["F"] / g["index"]).corr(g["F_parity"] / g["index"])),
        "median_F_over_index": float((g["F"] / g["index"]).median()),
        "max_F_over_index": float((g["F"] / g["index"]).max()),
    }


def deribit_call_put_consistency(panel: pd.DataFrame) -> dict:
    """Call against put implied volatility at the same strike, expiry and day.

    On a forward-correct panel the two must agree; a large gap is the signature
    of pricing both legs against the wrong forward.
    """
    w = panel.pivot_table(index=["date", "expiry_ms", "strike"], columns="opt_type",
                          values="iv", aggfunc="mean").dropna()
    if w.empty:
        return {"n_pairs": 0}
    gap = (w["C"] - w["P"]).abs() * VOL
    return {"n_pairs": int(gap.size), **_abs_stats(gap)}


def forward_routes_check(forwards: pd.DataFrame, min_pairs: int = 5) -> dict:
    """The forward taken from the exchange's IVs against the mark-parity forward.

    Both are model-free in the sense that matters: the first uses each trade's
    price and the exchange's own volatility, the second only asks what forward
    makes a call and a put at the same strike imply the same volatility, which
    is a parity identity.  They are not the same number at a long expiry, and
    the difference is reported rather than averaged away.
    """
    g = forwards[forwards["pairs_n"] >= min_pairs].dropna(subset=["ratio", "ratio_pairs"])
    if g.empty:
        return {"groups_compared": 0}
    diff = (g["ratio_pairs"] - g["ratio"]) * 1e4
    out = {
        "groups_compared": int(len(g)),
        "median_pairs": float(g["pairs_n"].median()),
        "median_diff_bps": float(diff.median()),
        "p10_diff_bps": float(diff.quantile(0.10)),
        "p90_diff_bps": float(diff.quantile(0.90)),
        "corr": float(g["ratio_pairs"].corr(g["ratio"])),
    }
    by_maturity = {}
    for lo, hi in ((0, 7), (7, 30), (30, 90), (90, 180), (180, 400)):
        sub = g[(g["T_group"] * 365.25 >= lo) & (g["T_group"] * 365.25 < hi)]
        if len(sub):
            by_maturity[f"{lo}-{hi}d"] = {
                "groups": int(len(sub)),
                "median_ratio": float(sub["ratio"].median()),
                "median_ratio_pairs": float(sub["ratio_pairs"].median()),
                "median_diff_bps": float((sub["ratio_pairs"] - sub["ratio"]).median() * 1e4),
            }
    out["by_maturity"] = by_maturity
    return out


def call_put_gap_by_dt(panel: pd.DataFrame, min_vega_usd: float = 50.0,
                       edges=(0.0, 0.5, 2.0, 6.0, 24.0)) -> pd.DataFrame:
    """The call/put gap against the time between the two legs' trades.

    If the gap is a forward error it does not care when the two legs traded; if
    it is the market moving, it grows with the time between them.  Only pairs
    with enough vega to identify an implied volatility at all are used.
    """
    d = panel[panel["iv"].notna() & (panel["vega_usd"] >= min_vega_usd)]
    w = d.pivot_table(index=["date", "expiry_ms", "strike"], columns="opt_type",
                      values=["iv", "t_ref_ms", "vega_usd"], aggfunc="mean").dropna().reset_index()
    if w.empty:
        return pd.DataFrame(columns=["dt_bucket_hours", "n_pairs", "median_gap_vol_pts",
                                     "p90_gap_vol_pts"])
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["gap"] = (w["iv_C"] - w["iv_P"]).abs() * VOL
    w["dt_hours"] = (w["t_ref_ms_C"] - w["t_ref_ms_P"]).abs() / 3.6e6
    w["bucket"] = pd.cut(w["dt_hours"], list(edges))
    rows = []
    for bucket, sub in w.groupby("bucket", observed=False):
        rows.append({"dt_bucket_hours": str(bucket), "n_pairs": int(len(sub)),
                     "median_gap_vol_pts": float(sub["gap"].median()) if len(sub) else float("nan"),
                     "p90_gap_vol_pts": float(sub["gap"].quantile(0.90)) if len(sub) else float("nan")})
    return pd.DataFrame(rows)


def intraday_drift(trades: pd.DataFrame, bucket_hours: float = 4.0, k_max: float = 0.15,
                   min_vega_usd: float = 20.0, min_trades: int = 3,
                   min_buckets: int = 3) -> dict:
    """How far a group's at-the-money volatility level moves inside one day.

    A call and a put at the same strike are two trades at two moments, so a
    full-day panel can show a call/put gap that is nothing but the market
    moving between them.  This measures that movement directly: the near-the-
    money trades of one (day, expiry) group are binned into ``bucket_hours``
    buckets and the spread of the bucket medians is the drift of that group's
    level — no model, no forward and no call/put pairing involved.
    """
    step = int(bucket_hours * 3600 * 1000)
    d = trades[trades["iv_t"].notna() & (trades["k"].abs() <= k_max)
               & (trades["vega"] >= min_vega_usd) & (trades["T"] > 0)].copy()
    if d.empty:
        return {"groups": 0}
    d["bucket"] = (d["ts"] // step) * step
    b = d.groupby(["date", "expiry_ms", "bucket"], as_index=False).agg(
        iv=("iv_t", "median"), n=("iv_t", "size"), T=("T", "median"))
    b = b[b["n"] >= min_trades]
    g = b.groupby(["date", "expiry_ms"]).agg(buckets=("iv", "size"), sd=("iv", "std"),
                                             T=("T", "median"))
    g = g[(g["buckets"] >= min_buckets) & g["sd"].notna()]
    if g.empty:
        return {"groups": 0}
    out = {
        "groups": int(len(g)),
        "bucket_hours": float(bucket_hours),
        "k_max": float(k_max),
        "min_vega_usd": float(min_vega_usd),
        "median_sd_vol_pts": float(g["sd"].median() * VOL),
        "p75_sd_vol_pts": float(g["sd"].quantile(0.75) * VOL),
        "by_maturity": {},
    }
    for lo, hi in ((0, 7), (7, 30), (30, 90), (90, 180), (180, 400)):
        sub = g[(g["T"] * 365.25 >= lo) & (g["T"] * 365.25 < hi)]
        if len(sub):
            out["by_maturity"][f"{lo}-{hi}d"] = {
                "groups": int(len(sub)),
                "median_sd_vol_pts": float(sub["sd"].median() * VOL),
                "p75_sd_vol_pts": float(sub["sd"].quantile(0.75) * VOL)}
    return out


def trade_iv_check(trades: list[dict]) -> dict:
    """Per trade: this lab's inversion of the traded premium at the trade-time
    index, against the exchange's own implied volatility for that same print.

    Deribit's contracts are coin-margined, so the premium in BTC times the index
    is the USD value of a vanilla payoff and Black-76 applies directly.  This
    check prices against the *index*, which is what the exchange's own IV does
    not do on a long expiry — the maturity breakdown is the evidence that the
    forward, not the inversion, is what has to be corrected.
    """
    premium, index, strike, T, is_call, iv_their = [], [], [], [], [], []
    for tr in trades:
        _, exp, k, opt_type = parse_deribit_symbol(tr["instrument_name"])
        idx = float(tr["index_price"])
        premium.append(float(tr["price"]) * idx)
        index.append(idx)
        strike.append(k)
        T.append((exp - int(tr["timestamp"])) / YEAR_MS)
        is_call.append(opt_type == "C")
        iv_their.append(float(tr["iv"]) / 100.0)
    d = pd.DataFrame({"premium": premium, "index": index, "K": strike, "T": T,
                      "is_call": is_call, "iv_their": iv_their})
    d = d[(d["T"] > 0) & (d["premium"] > 0)]
    with np.errstate(all="ignore"):
        d["iv"] = iv_from_price_vec(d["premium"], d["index"], d["K"], d["T"], d["is_call"])
    ok = d["iv"].notna()
    err = (d.loc[ok, "iv"] - d.loc[ok, "iv_their"]).abs() * VOL
    out = {"n_trades": int(len(d)), "n_inverted": int(ok.sum()),
           "share_inverted": float(ok.mean())}
    out.update(_abs_stats(err))
    buckets = pd.cut(d.loc[ok, "T"], [0, 7 / 365, 30 / 365, 180 / 365, 5])
    out["median_vol_pts_by_maturity"] = {
        str(k): float(v) for k, v in err.groupby(buckets, observed=False).median().items()}
    return out


def snapshot_summary(quotes: pd.DataFrame, panel: pd.DataFrame, k_max: float = 0.8) -> dict:
    """Headline validation numbers for the Bybit snapshot."""
    par = parity_table(quotes)
    return {
        "n_expiries_chain": int(par.shape[0]),
        "n_expiries_panel": int(panel["T"].nunique()),
        "n_quotes_chain": int(quotes.shape[0]),
        "n_quotes_below_1d": int((quotes["T"] < 1.0 / 365.0).sum()),
        "n_panel_rows": int(panel.shape[0]),
        "df_min": float(par["df"].min()), "df_max": float(par["df"].max()),
        "max_abs_rel_diff_F_vs_underlying": float(par["rel_diff_vs_underlying"].abs().max()),
        "iv_vs_mark_iv_panel": bybit_iv_check(quotes, k_max=k_max),
        "iv_vs_mark_iv_full_chain": bybit_iv_check(quotes),
        "call_put": call_put_consistency(panel),
    }
