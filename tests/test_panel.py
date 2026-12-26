"""The panel builder, on a synthetic tape whose answer is known in advance."""
from datetime import datetime, timezone

import numpy as np
import pytest

from src.black import YEAR_MS, black76, vega
from src.fetch_data import _forward_curve, _trade_frame, build_panel
from src.symbols import expiry_ms

CODE = "26MAR26"
INDEX = 100000.0
RATIO = 1.01          # the forward the tape is generated at, over the index
SIGMA0, SKEW, CURV = 0.55, -0.10, 0.60
N_STRIKES = 12
TRADES_PER_LEG = 4
STRIKES = np.round(np.linspace(70000.0, 140000.0, N_STRIKES))


def _smile(k):
    return SIGMA0 + SKEW * k + CURV * k * k


def _tape():
    """A tape priced at the *quoted* strike, which is what the symbol carries."""
    exp = expiry_ms(CODE)
    base = int(datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    trades = []
    for i, K in enumerate(STRIKES):
        for cp in ("C", "P"):
            for j in range(TRADES_PER_LEG):
                ts = base + (i * 7 + j) * 60_000
                T = (exp - ts) / YEAR_MS
                F = RATIO * INDEX
                sigma = _smile(np.log(K / F))
                usd = black76(F, K, T, sigma, 1.0, cp)
                trades.append({
                    "instrument_name": f"BTC-{CODE}-{K:.0f}-{cp}", "timestamp": ts,
                    "index_price": INDEX, "amount": 1.0 + j, "price": usd / INDEX,
                    "mark_price": usd / INDEX, "iv": sigma * 100.0,
                    "direction": "buy" if j % 2 == 0 else "sell",
                })
    return trades


def test_panel_recovers_the_forward_and_the_smile():
    frame = _trade_frame(_tape())
    panel = build_panel(frame, _forward_curve(frame))
    assert len(panel) == 2 * N_STRIKES
    assert (panel["n_trades"] == TRADES_PER_LEG).all()
    assert panel["F_over_index"].median() == pytest.approx(RATIO, abs=1e-9)
    expected = _smile(np.log(panel["strike"].to_numpy(float) / (RATIO * INDEX)))
    assert np.allclose(panel["iv"].to_numpy(float), expected, atol=1e-9)
    # the two independent forward routes agree on a tape that is internally consistent
    assert panel["ratio_pairs"].median() == pytest.approx(RATIO, abs=1e-4)


def test_vega_column_is_the_trade_weighted_usd_per_vol_point():
    frame = _trade_frame(_tape())
    panel = build_panel(frame, _forward_curve(frame))
    exp = expiry_ms(CODE)
    K = frame["strike"].to_numpy(float)
    T = (exp - frame["ts"].to_numpy(float)) / YEAR_MS
    sigma = _smile(np.log(K / (RATIO * INDEX)))
    per_trade = vega(RATIO * INDEX, K, T, sigma, 1.0) / 100.0
    w = frame["amount"].to_numpy(float)
    expected = (frame.assign(w=per_trade * w).groupby("instrument")["w"].sum()
                / frame.groupby("instrument")["amount"].sum())
    got = panel.set_index("instrument")["vega_usd"]
    assert np.allclose(got.loc[expected.index].to_numpy(float), expected.to_numpy(float),
                       rtol=1e-9)


def test_snapshot_window_keeps_only_the_trades_near_the_day_reference():
    frame = _trade_frame(_tape())
    forwards = _forward_curve(frame)
    full = build_panel(frame, forwards)
    narrow = build_panel(frame, forwards, window_hours=0.05)
    assert 0 < len(narrow) < len(full)
    assert (narrow["n_trades"] < TRADES_PER_LEG).any()
    assert narrow["n_trades"].sum() < full["n_trades"].sum()
    # liquidity of the full day stays visible on the windowed panel
    assert (narrow["n_trades_day"] == TRADES_PER_LEG).all()
    assert np.allclose(narrow["t_ref_ms"].to_numpy(float),
                       narrow["t_day_ms"].to_numpy(float), atol=0.05 * 3600 * 1000)
