"""The panel-level validation helpers, on inputs whose answer is known."""
import numpy as np
import pandas as pd
import pytest

from src.black import YEAR_MS, black76
from src.symbols import expiry_ms
from src.validation import (call_put_gap_by_dt, forward_routes_check, intraday_drift,
                            trade_iv_check)

CODE = "26MAR26"
INDEX = 100000.0
STEP_4H = int(4 * 3600 * 1000)


def _trade(ts: int, strike: float, cp: str, sigma: float, F: float = INDEX,
           index: float = INDEX) -> dict:
    T = (expiry_ms(CODE) - ts) / YEAR_MS
    return {"instrument_name": f"BTC-{CODE}-{strike:.0f}-{cp}", "timestamp": ts,
            "index_price": index, "price": black76(F, strike, T, sigma, 1.0, cp) / index,
            "iv": sigma * 100.0, "amount": 1.0, "mark_price": 0.0, "direction": "buy"}


def test_trade_iv_check_is_exact_when_the_exchange_prices_at_the_index():
    ts = int(pd.Timestamp("2026-01-05T12:00:00Z").value // 10**6)
    trades = [_trade(ts, K, cp, 0.55)
              for K in (80000.0, 100000.0, 120000.0) for cp in ("C", "P")]
    out = trade_iv_check(trades)
    assert out["n_trades"] == 6
    assert out["share_inverted"] == pytest.approx(1.0)
    assert out["median_vol_pts"] < 1e-6


def test_trade_iv_check_shows_the_forward_when_the_exchange_prices_at_one():
    ts = int(pd.Timestamp("2026-01-05T12:00:00Z").value // 10**6)
    trades = [_trade(ts, K, cp, 0.55, F=INDEX * 1.03)
              for K in (80000.0, 100000.0, 120000.0) for cp in ("C", "P")]
    out = trade_iv_check(trades)
    assert out["median_vol_pts"] > 0.5


def test_intraday_drift_recovers_the_spread_of_the_bucket_levels():
    levels = [0.50, 0.52, 0.49, 0.51]
    noise = [-0.0005, -0.0002, 0.0, 0.0002, 0.0005]
    rows = []
    for j, level in enumerate(levels):
        for i, eps in enumerate(noise):
            rows.append({"date": "2026-01-05", "expiry_ms": expiry_ms(CODE),
                         "ts": STEP_4H * 1000 + j * STEP_4H + i * 1000,
                         "iv_t": level + eps, "k": 0.01 * i, "vega": 50.0, "T": 0.1})
    out = intraday_drift(pd.DataFrame(rows))
    assert out["groups"] == 1
    assert out["median_sd_vol_pts"] == pytest.approx(np.std(levels, ddof=1) * 100.0, rel=1e-9)
    assert "30-90d" in out["by_maturity"]


def test_intraday_drift_needs_enough_buckets_and_trades():
    rows = [{"date": "2026-01-05", "expiry_ms": expiry_ms(CODE), "ts": STEP_4H * 1000 + i,
             "iv_t": 0.5, "k": 0.0, "vega": 50.0, "T": 0.1} for i in range(5)]
    assert intraday_drift(pd.DataFrame(rows))["groups"] == 0


def test_call_put_gap_grows_with_the_time_between_the_legs():
    rows = []
    for i, (dt_hours, gap) in enumerate([(0.1, 0.01)] * 4 + [(5.0, 0.06)] * 4):
        base = 1_767_571_200_000
        for cp, sign in (("C", 1.0), ("P", -1.0)):
            rows.append({"date": "2026-01-05", "expiry_ms": expiry_ms(CODE),
                         "strike": 90000.0 + 1000.0 * i, "opt_type": cp,
                         "iv": 0.5 + sign * gap / 2.0, "vega_usd": 100.0,
                         "t_ref_ms": base + (0 if cp == "C" else int(dt_hours * 3.6e6))})
    out = call_put_gap_by_dt(pd.DataFrame(rows)).set_index("dt_bucket_hours")
    assert out.loc["(0.0, 0.5]", "n_pairs"] == 4
    assert out.loc["(0.0, 0.5]", "median_gap_vol_pts"] == pytest.approx(1.0)
    assert out.loc["(2.0, 6.0]", "median_gap_vol_pts"] == pytest.approx(6.0)


def test_forward_routes_check_compares_the_two_routes_in_bps():
    rows = [{"date": "2026-01-05", "expiry_ms": i, "T_group": 0.01 * (i + 1),
             "ratio": 1.0 + 0.001 * i, "ratio_pairs": 1.0 + 0.001 * i + 0.0002,
             "pairs_n": 10} for i in range(10)]
    rows.append({**rows[0], "expiry_ms": 99, "pairs_n": 2})
    out = forward_routes_check(pd.DataFrame(rows))
    assert out["groups_compared"] == 10
    assert out["median_diff_bps"] == pytest.approx(2.0)
    assert out["corr"] == pytest.approx(1.0, abs=1e-9)
    assert set(out["by_maturity"]) == {"0-7d", "7-30d", "30-90d"}


def test_forward_routes_check_reports_zero_groups_when_nothing_qualifies():
    out = forward_routes_check(pd.DataFrame({"ratio": [], "ratio_pairs": [], "pairs_n": [],
                                             "T_group": [], "date": [], "expiry_ms": []}))
    assert out == {"groups_compared": 0}
