"""Fetch the pinned inputs.

Two free, public, no-auth endpoints:

* **Bybit** ``/v5/market/tickers`` — a full option-chain snapshot.  Bybit's
  options are USDT-settled, so the standard Black-76/vanilla machinery applies
  exactly.  This is the surface we calibrate and extract the density from.
* **Deribit** ``history.deribit.com`` — every historical option *trade*, with
  the exchange's own implied volatility, index price and mark price on each
  print.  Checked 2026-12-26: the live host returned no trades at all for a
  window 55 days old, so the history host is what makes a 90-day transaction
  panel possible.  Deribit's contracts are coin-margined; see the README for
  what that means for the test.

Raw responses are cached in ``data/raw`` (git-ignored).  Neither venue serves a
stable historical snapshot, so the normalised datasets the analysis reads are
committed under ``data/frozen`` — that is the pin.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.black import YEAR_MS, forward_from_price, iv_from_price_vec, vega  # noqa: E402
from src.symbols import parse_bybit_symbol, parse_deribit_symbol  # noqa: E402
from src.validation import (deribit_call_put_consistency, deribit_forward_check,  # noqa: E402
                            deribit_panel_iv_check, forward_routes_check, intraday_drift,
                            taker_bounce, trade_iv_check)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FROZEN = ROOT / "data" / "frozen"

BYBIT = "https://api.bybit.com/v5/market"
DERIBIT = "https://history.deribit.com/api/v2/public"

SNAPSHOT_CURRENCIES = ("BTC", "ETH")
TRADE_CURRENCIES = ("BTC",)
TRADE_DAYS = 90
TRADE_WINDOW_HOURS = 24
SNAPSHOT_WINDOW_HOURS = 2.0
DAY_MS = 86400 * 1000


def _get(url: str, params: dict, tries: int = 6) -> dict:
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001 - retry on anything transient
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {tries} tries: {last}")


# --------------------------------------------------------------------------- #
# Bybit chain snapshot
# --------------------------------------------------------------------------- #
def fetch_bybit_instruments(base: str) -> list[dict]:
    out, cursor = [], ""
    while True:
        params = {"category": "option", "baseCoin": base, "limit": 500}
        if cursor:
            params["cursor"] = cursor
        res = _get(f"{BYBIT}/instruments-info", params)["result"]
        out += res["list"]
        cursor = res.get("nextPageCursor") or ""
        if not cursor:
            return out


def fetch_bybit_tickers(base: str) -> tuple[list[dict], int]:
    payload = _get(f"{BYBIT}/tickers", {"category": "option", "baseCoin": base})
    return payload["result"]["list"], int(payload["time"])


def build_chain(base: str, tickers: list[dict], instruments: list[dict], snap_ms: int) -> pd.DataFrame:
    meta = {i["symbol"]: i for i in instruments}
    rows = []
    for t in tickers:
        sym = t["symbol"]
        if sym not in meta:
            continue
        b, exp, strike, opt_type = parse_bybit_symbol(sym)
        rows.append({
            "symbol": sym, "base": b, "expiry_ms": exp, "strike": strike, "opt_type": opt_type,
            "mark_price": float(t["markPrice"]), "mark_iv": float(t["markIv"]),
            "bid1_price": float(t["bid1Price"]), "ask1_price": float(t["ask1Price"]),
            "bid1_iv": float(t["bid1Iv"]), "ask1_iv": float(t["ask1Iv"]),
            "index_price": float(t["indexPrice"]), "underlying_price": float(t["underlyingPrice"]),
            "open_interest": float(t["openInterest"]), "volume24h": float(t["volume24h"]),
            "delta": float(t["delta"]), "gamma": float(t["gamma"]),
            "theta": float(t["theta"]), "vega": float(t["vega"]),
            "delivery_ms_exchange": int(meta[sym]["deliveryTime"]),
            "tick_size": float(meta[sym]["priceFilter"]["tickSize"]),
            "snapshot_ms": snap_ms,
        })
    return pd.DataFrame(rows).sort_values(["base", "expiry_ms", "strike", "opt_type"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Deribit trade history
# --------------------------------------------------------------------------- #
def day_windows(end_ms: int, days: int, hours: int) -> list[tuple[int, int]]:
    """The last ``hours`` of each of the ``days`` complete UTC days before ``end_ms``."""
    last_day_end = (end_ms // DAY_MS) * DAY_MS
    span = hours * 3600 * 1000
    return [(last_day_end - i * DAY_MS - span, last_day_end - i * DAY_MS)
            for i in range(days)][::-1]


def fetch_deribit_window(currency: str, start_ms: int, end_ms: int,
                         pause: float = 0.15, max_pages: int = 60) -> tuple[list[dict], bool]:
    """Every option trade in [start_ms, end_ms], paginated forward by timestamp.

    Returns the trades and whether the window was exhausted; a busy day can need
    more than a handful of pages, so the caller refuses to cache a short read.
    """
    out, seen, cursor, complete = [], set(), start_ms, False
    for _ in range(max_pages):
        res = _get(f"{DERIBIT}/get_last_trades_by_currency_and_time", {
            "currency": currency, "kind": "option", "start_timestamp": cursor,
            "end_timestamp": end_ms, "count": 1000, "sorting": "asc"})["result"]
        trades = res["trades"]
        if not trades:
            complete = True
            break
        for tr in trades:
            if tr["trade_id"] not in seen:
                seen.add(tr["trade_id"])
                out.append(tr)
        last = max(t["timestamp"] for t in trades)
        if not res.get("has_more") or last >= end_ms - 1:
            complete = True
            break
        if last + 1 <= cursor:
            break
        cursor = last + 1
        time.sleep(pause)
    return out, complete


def _read_cached_day(path: Path, end_ms: int, tol_ms: int = 30 * 60 * 1000) -> list[dict] | None:
    """Cached trades for one day, or ``None`` if the file looks truncated.

    A page cap that stops short of the window end is invisible in the row count,
    so the last trade's timestamp is checked against the window: a day that
    stops half a day early is treated as absent and fetched again.
    """
    with gzip.open(path, "rt") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows or max(r["timestamp"] for r in rows) < end_ms - tol_ms:
        return None
    return rows


def fetch_deribit_days(currency: str, end_ms: int, days: int, hours: int) -> tuple[list[dict], list[str]]:
    """One cached file per UTC day so an interrupted fetch resumes where it stopped."""
    currency_dir = RAW / f"deribit_{currency}"
    currency_dir.mkdir(parents=True, exist_ok=True)
    trades, stamps = [], []
    for start, end in day_windows(end_ms, days, hours):
        stamp = datetime.fromtimestamp(start / 1000, tz=timezone.utc).strftime("%Y%m%d")
        path = currency_dir / f"{stamp}_{hours}h.jsonl.gz"
        marker = currency_dir / f"{stamp}_{hours}h.INCOMPLETE"
        rows = _read_cached_day(path, end) if path.exists() and not marker.exists() else None
        if rows is None:
            rows, complete = fetch_deribit_window(currency, start, end)
            if not complete:
                marker.write_text("truncated")
                raise RuntimeError(f"{stamp}: pagination did not reach the end of the window")
            marker.unlink(missing_ok=True)
            with gzip.open(path, "wt") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in rows))
            time.sleep(0.1)
        trades += rows
        stamps.append(stamp)
        print(f"  {stamp}: {len(rows):5d} trades", flush=True)
    return trades, stamps


def _weighted(df: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    vol = df["volume"].to_numpy()
    return {c: df[f"w_{c}"].to_numpy() / vol for c in cols}


def _trade_frame(trades: list[dict]) -> pd.DataFrame:
    """One row per trade with the fields the panels need.

    Deribit's contracts are coin-margined: premium and mark are quoted in coin,
    and multiplying by the index at the print gives the USD value of the vanilla
    payoff ``max(S - K, 0)``, which is what Black-76 prices.
    """
    recs = []
    for tr in trades:
        base, exp, strike, opt_type = parse_deribit_symbol(tr["instrument_name"])
        idx = float(tr["index_price"])
        recs.append({
            "date": datetime.fromtimestamp(tr["timestamp"] / 1000, tz=timezone.utc).date().isoformat(),
            "instrument": tr["instrument_name"], "base": base, "expiry_ms": exp,
            "strike": strike, "opt_type": opt_type, "ts": int(tr["timestamp"]),
            "index": idx, "amount": float(tr["amount"]),
            "premium_usd": float(tr["price"]) * idx, "mark_usd": float(tr["mark_price"]) * idx,
            "iv_their": float(tr["iv"]) / 100.0,
            "buy": 1.0 if tr["direction"] == "buy" else 0.0,
        })
    df = pd.DataFrame(recs).sort_values(["date", "instrument", "ts"]).reset_index(drop=True)
    return df[df["amount"] > 0].reset_index(drop=True)


def _pair_ratio(g: pd.DataFrame, price_col: str, lo: float = 0.90, hi: float = 1.20,
                iters: int = 32, min_pairs: int = 5) -> tuple[float, int]:
    """The F/index that makes the call and the put at one strike imply the same
    volatility, from the prices in ``price_col``.

    A call's implied volatility falls and a put's rises as the forward used to
    invert them rises, so the weighted gap is monotone in the ratio and a
    bisection finds its zero.  Weights are ``1/(1/vega_C^2 + 1/vega_P^2)``, the
    inverse variance of the gap under equal price noise, which keeps the deep
    wings — where an implied volatility is barely identified — from dominating.
    """
    is_call = (g["opt_type"] == "C").to_numpy()
    K = g["strike"].to_numpy(float)
    T = g["T"].to_numpy(float)
    idx = g["index"].to_numpy(float)
    price = g[price_col].to_numpy(float)
    _uniq, inv = np.unique(K, return_inverse=True)
    n = _uniq.size
    has_c = np.zeros(n, bool)
    has_p = np.zeros(n, bool)
    np.logical_or.at(has_c, inv, is_call)
    np.logical_or.at(has_p, inv, ~is_call)
    both = has_c & has_p
    if int(both.sum()) < min_pairs:
        return float("nan"), int(both.sum())

    def gap(r: float) -> float:
        F = r * idx
        iv = iv_from_price_vec(price, F, K, T, is_call)
        v = vega(F, K, T, np.where(np.isfinite(iv), iv, 0.5), 1.0) / 100.0
        ok = np.isfinite(iv) & np.isfinite(v) & (v > 0)
        w = np.where(ok, 1.0 / np.maximum(v, 1e-9) ** 2, 0.0)
        wc = np.bincount(inv, weights=w * is_call, minlength=n)
        wp = np.bincount(inv, weights=w * (~is_call), minlength=n)
        ic = np.bincount(inv, weights=w * is_call * np.nan_to_num(iv), minlength=n)
        ip = np.bincount(inv, weights=w * (~is_call) * np.nan_to_num(iv), minlength=n)
        use = both & (wc > 0) & (wp > 0)
        if not use.any():
            return float("nan")
        return float(np.sum(ic[use] / wc[use] - ip[use] / wp[use]))

    with np.errstate(all="ignore"):
        glo, ghi = gap(lo), gap(hi)
        if not (np.isfinite(glo) and np.isfinite(ghi) and glo > 0.0 > ghi):
            return float("nan"), int(both.sum())
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if gap(mid) > 0.0:
                lo = mid
            else:
                hi = mid
    return 0.5 * (lo + hi), int(both.sum())


def _forward_curve(df: pd.DataFrame, min_trades: int = 3, min_group_trades: int = 30,
                   min_pairs: int = 5) -> pd.DataFrame:
    """Per (day, expiry): the forward as a ratio to the index.

    Deribit's contracts are coin-margined but pay the vanilla USD payoff
    ``max(S - K, 0)``, so the right Black-76 forward is the *forward*, not the
    index — and in a contango market the two differ by percent, which is enough
    to move an implied volatility by ten vol points on a one-year expiry.

    Each trade carries the exchange's own IV, so the forward that reproduces its
    price at that IV can be solved directly; only near-the-forward trades are
    used, because the price of a deep wing barely moves with the forward.  The
    per-group median is the curve point; a group too thin to estimate borrows
    the day's curve, interpolated in maturity.

    ``ratio_pairs`` is an independent cross-check on the exchange's *mark*
    prices: the ratio that makes a call and a put at the same strike imply the
    same volatility, which needs no IV from the exchange at all.
    """
    T = (df["expiry_ms"] - df["ts"]) / YEAR_MS
    sigma = df["iv_their"].to_numpy(float)
    ok = ((T > 1.0 / 365.0) & (sigma > 0.01) & (sigma < 5.0)).to_numpy()
    F = np.full(len(df), np.nan)
    with np.errstate(all="ignore"):
        F[ok] = forward_from_price(df["strike"].to_numpy(float)[ok], T.to_numpy(float)[ok],
                                   sigma[ok], df["premium_usd"].to_numpy(float)[ok],
                                   (df["opt_type"] == "C").to_numpy()[ok],
                                   0.4 * df["index"].to_numpy(float)[ok],
                                   2.5 * df["index"].to_numpy(float)[ok])
        k = np.log(df["strike"].to_numpy(float) / F)
        s = sigma * np.sqrt(np.maximum(T.to_numpy(float), 1e-12))
        d1 = (-k + 0.5 * s * s) / np.maximum(s, 1e-12)
    use = np.isfinite(F) & (np.abs(d1) <= 1.0)

    d = df.loc[use, ["date", "expiry_ms", "index"]].copy()
    d["ratio_trade"] = F[use] / d["index"].to_numpy(float)
    est = d.groupby(["date", "expiry_ms"], as_index=False).agg(
        ratio=("ratio_trade", "median"), forward_n=("ratio_trade", "size"),
        forward_std=("ratio_trade", "std"))
    base = df.assign(T_trade=T).groupby(["date", "expiry_ms"], as_index=False).agg(
        index=("index", "median"), T_group=("T_trade", "median"))
    g = base.merge(est, on=["date", "expiry_ms"], how="left")

    # a thin group borrows the day's curve: interpolate F/index in maturity
    for _date, sub in g.groupby("date"):
        good = sub[sub["forward_n"] >= min_trades]
        if good.empty:
            g.loc[sub.index, "ratio"] = 1.0
            continue
        g.loc[sub.index, "ratio"] = np.interp(sub["T_group"].to_numpy(float),
                                              good["T_group"].to_numpy(float),
                                              good["ratio"].to_numpy(float))
    g["forward_n"] = g["forward_n"].fillna(0).astype(int)
    g["forward_std"] = g["forward_std"].fillna(0.0)

    pairs = []
    d2 = df.assign(T=T)
    for (date, exp), sub in d2.groupby(["date", "expiry_ms"]):
        if len(sub) < min_group_trades:
            continue
        r, n = _pair_ratio(sub, "mark_usd", min_pairs=min_pairs)
        if np.isfinite(r):
            pairs.append({"date": date, "expiry_ms": exp, "ratio_pairs": r, "pairs_n": n})
    if pairs:
        g = g.merge(pd.DataFrame(pairs), on=["date", "expiry_ms"], how="left")
    else:
        g["ratio_pairs"] = np.nan
        g["pairs_n"] = 0
    g["pairs_n"] = g["pairs_n"].fillna(0).astype(int)
    return g[["date", "expiry_ms", "T_group", "ratio", "forward_n", "forward_std",
              "ratio_pairs", "pairs_n"]]


def _invert_trades(df: pd.DataFrame, forwards: pd.DataFrame) -> pd.DataFrame:
    """Per trade: the implied volatility this lab inverts, at the trade's own
    time state — its own index, its own time to expiry and the day's forward."""
    d = df.merge(forwards, on=["date", "expiry_ms"], how="left")
    d["T"] = (d["expiry_ms"] - d["ts"]) / YEAR_MS
    d["F"] = d["ratio"] * d["index"]
    d["k"] = np.log(d["strike"] / d["F"])
    is_call = (d["opt_type"] == "C").to_numpy()
    with np.errstate(all="ignore"):
        d["iv_t"] = iv_from_price_vec(d["premium_usd"], d["F"], d["strike"], d["T"], is_call)
        d["iv_mark_t"] = iv_from_price_vec(d["mark_usd"], d["F"], d["strike"], d["T"], is_call)
        d["vega"] = vega(d["F"].to_numpy(float), d["strike"].to_numpy(float),
                         d["T"].to_numpy(float), d["iv_t"].to_numpy(float), 1.0) / 100.0
    return d


def _day_reference(d: pd.DataFrame) -> pd.DataFrame:
    """The day's volume-weighted trade time: the centre of its snapshot window."""
    ref = (d.assign(wt=d["amount"] * d["ts"]).groupby("date", as_index=False)
             .agg(wt=("wt", "sum"), vol=("amount", "sum")))
    ref["t_day_ms"] = ref["wt"] / ref["vol"]
    return ref[["date", "t_day_ms"]]


def _aggregate(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (day, instrument) from the trades of ``d``.

    Every quantity is a volume-weighted average of per-trade values, so a row
    never mixes two different market states: the volatility is the average of
    the trades' own implied volatilities, not the volatility of an averaged
    price.  ``iv_even`` / ``iv_odd`` split the row's trades by arrival order, so
    the analysis can separate a real mispricing from trade noise.
    """
    d = d.copy()
    d["order"] = d.groupby(["date", "instrument"]).cumcount()
    d["even"] = (d["order"] % 2 == 0).astype(float)
    d["odd"] = 1.0 - d["even"]
    d["w"] = d["amount"]
    cols = ["ts", "index", "premium_usd", "mark_usd", "iv_their", "iv_t", "iv_mark_t", "buy", "vega"]
    for col in cols:
        d[f"w_{col}"] = d["w"] * d[col]

    keys = ["date", "instrument"]
    out = d.groupby(keys, as_index=False).agg(
        base=("base", "first"), expiry_ms=("expiry_ms", "first"),
        strike=("strike", "first"), opt_type=("opt_type", "first"),
        n_trades=("amount", "size"), volume=("amount", "sum"),
        T=("T", "median"), F=("F", "median"), k=("k", "median"),
        ratio=("ratio", "first"), forward_n=("forward_n", "first"),
        forward_std=("forward_std", "first"), ratio_pairs=("ratio_pairs", "first"),
        pairs_n=("pairs_n", "first"))
    sums = d.groupby(keys, as_index=False)[[f"w_{c}" for c in cols]].sum()
    out = out.merge(sums, on=keys)
    wavg = _weighted(out, cols)
    out["t_ref_ms"] = wavg["ts"]
    out["index_vwap"] = wavg["index"]
    out["premium_vwap"] = wavg["premium_usd"]
    out["mark_vwap"] = wavg["mark_usd"]
    out["iv"] = wavg["iv_t"]
    out["iv_mark"] = wavg["iv_mark_t"]
    out["iv_their_vwap"] = wavg["iv_their"]
    out["buy_share"] = wavg["buy"]
    out["vega_usd"] = wavg["vega"]

    for half in ("even", "odd"):
        sub = d[d[half] > 0]
        agg = sub.groupby(keys, as_index=False).agg(
            w=("amount", "sum"), w_iv=("w_iv_t", "sum"), w_iv_their=("w_iv_their", "sum"),
            n=("amount", "size"))
        agg[f"iv_{half}"] = agg["w_iv"] / agg["w"]
        agg[f"iv_their_{half}"] = agg["w_iv_their"] / agg["w"]
        out = out.merge(agg[keys + [f"iv_{half}", f"iv_their_{half}", "n"]]
                        .rename(columns={"n": f"n_{half}"}), on=keys, how="left")
    return out


def build_panel(df: pd.DataFrame, forwards: pd.DataFrame,
                window_hours: float | None = None,
                inverted: pd.DataFrame | None = None) -> pd.DataFrame:
    """The (day, instrument) panel, optionally restricted to a synchronous window.

    With ``window_hours`` only the trades within that many hours of the day's
    volume-weighted trade time are used, so every row of a day is measured over
    (nearly) the same market state and a fitted surface is a snapshot rather
    than a 24-hour average.  The full-day trade count and volume are kept as
    ``n_trades_day`` / ``volume_day`` so liquidity is still visible.

    ``inverted`` is the output of :func:`_invert_trades` when the caller already
    has it; the per-trade inversion is the expensive step.
    """
    d = _invert_trades(df, forwards) if inverted is None else inverted
    ref = _day_reference(d)
    day = d.groupby(["date", "instrument"], as_index=False).agg(
        n_trades_day=("amount", "size"), volume_day=("amount", "sum"))
    d = d.merge(ref, on="date")
    if window_hours is not None:
        keep = (d["ts"] - d["t_day_ms"]).abs() <= window_hours * 3600 * 1000
        d = d[keep]
    out = (_aggregate(d).merge(day, on=["date", "instrument"], how="left")
                     .merge(ref, on="date", how="left"))
    out["F_over_index"] = out["F"] / out["index_vwap"]
    keep = ["date", "instrument", "base", "expiry_ms", "strike", "opt_type",
            "t_ref_ms", "t_day_ms", "T", "k", "F", "F_over_index",
            "forward_n", "forward_std", "ratio_pairs", "pairs_n",
            "index_vwap", "premium_vwap", "mark_vwap", "iv", "iv_mark",
            "iv_their_vwap", "iv_their_even", "iv_their_odd", "iv_even", "iv_odd",
            "n_even", "n_odd", "n_trades", "volume", "n_trades_day", "volume_day",
            "buy_share", "vega_usd"]
    return (out[keep].sort_values(["date", "expiry_ms", "strike", "opt_type"])
            .reset_index(drop=True))


def build_daily_panel(trades: list[dict]) -> pd.DataFrame:
    """The full-day panel from raw trades (kept as the module's entry point)."""
    frame = _trade_frame(trades)
    return build_panel(frame, _forward_curve(frame), window_hours=None)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(force: bool = False, days: int = TRADE_DAYS, hours: int = TRADE_WINDOW_HOURS) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    FROZEN.mkdir(parents=True, exist_ok=True)
    manifest = {"fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": {}}

    chains = []
    for base in SNAPSHOT_CURRENCIES:
        raw = RAW / f"bybit_{base}_tickers.json"
        if force or not raw.exists():
            tickers, snap_ms = fetch_bybit_tickers(base)
            instruments = fetch_bybit_instruments(base)
            raw.write_text(json.dumps({"time": snap_ms, "tickers": tickers, "instruments": instruments}))
        blob = json.loads(raw.read_text())
        chains.append(build_chain(base, blob["tickers"], blob["instruments"], blob["time"]))
    chain = pd.concat(chains, ignore_index=True)
    stamp = datetime.fromtimestamp(chain["snapshot_ms"].iloc[0] / 1000, tz=timezone.utc).strftime("%Y%m%d")
    chain_path = FROZEN / f"bybit_chain_{stamp}.parquet"
    chain.to_parquet(chain_path, index=False)
    manifest["files"][chain_path.name] = {"rows": int(len(chain)), "sha256": _sha256(chain_path)}
    manifest["bybit_snapshot_ms"] = int(chain["snapshot_ms"].iloc[0])

    end_ms = int(chain["snapshot_ms"].iloc[0])
    for cur in TRADE_CURRENCIES:
        print(f"Deribit {cur}: {days} daily windows of {hours}h", flush=True)
        trades, stamps = fetch_deribit_days(cur, end_ms, days, hours)
        print(f"  checking {len(trades)} trades against the exchange's own IVs", flush=True)
        manifest[f"deribit_{cur}_trade_iv_check"] = trade_iv_check(trades)

        print("  forward curve", flush=True)
        frame = _trade_frame(trades)
        forwards = _forward_curve(frame)
        fwd_path = FROZEN / f"deribit_{cur.lower()}_forwards.parquet"
        forwards.to_parquet(fwd_path, index=False)
        manifest["files"][fwd_path.name] = {"rows": int(len(forwards)), "sha256": _sha256(fwd_path)}
        manifest[f"deribit_{cur}_forward_routes"] = forward_routes_check(forwards)

        print("  per-trade inversion", flush=True)
        inverted = _invert_trades(frame, forwards)
        manifest[f"deribit_{cur}_intraday_drift"] = intraday_drift(inverted)

        for name, window in (("daily", None), ("snapshot", SNAPSHOT_WINDOW_HOURS)):
            print(f"  {name} panel", flush=True)
            panel = build_panel(frame, forwards, window_hours=window, inverted=inverted)
            panel_path = FROZEN / f"deribit_{cur.lower()}_{name}.parquet"
            panel.to_parquet(panel_path, index=False)
            manifest["files"][panel_path.name] = {"rows": int(len(panel)),
                                                  "sha256": _sha256(panel_path)}
            manifest[f"deribit_{cur}_{name}"] = {
                "window_hours": window,
                "rows": int(len(panel)),
                "trades": int(panel["n_trades"].sum()),
                "forward_check": deribit_forward_check(panel),
                "call_put": deribit_call_put_consistency(panel),
                "panel_iv_vs_theirs": deribit_panel_iv_check(panel),
                "taker_bounce": taker_bounce(panel),
            }
            print(f"    {len(panel)} rows, {panel['date'].nunique()} days, "
                  f"{int(panel['n_trades'].sum())} trades", flush=True)
        manifest[f"deribit_{cur}_window"] = {
            "days": days, "hours_per_day": hours, "first_day": stamps[0], "last_day": stamps[-1],
            "trades": len(trades), "instruments": int(frame["instrument"].nunique()),
        }

    (FROZEN / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    force = "--force" in sys.argv
    print(json.dumps(fetch(force=force), indent=2))
