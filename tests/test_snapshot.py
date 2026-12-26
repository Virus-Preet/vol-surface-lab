import numpy as np
import pandas as pd
import pytest

from src.black import YEAR_MS, black76
from src.snapshot import calibration_panel, chain_quotes

SNAP_MS = 1_700_000_000_000


def _chain(F: float = 100.0, sigma: float = 0.5, T: float = 0.5,
           strikes=(80.0, 90.0, 100.0, 110.0, 120.0), base: str = "BTC") -> pd.DataFrame:
    expiry_ms = SNAP_MS + int(T * YEAR_MS)
    rows = []
    for K in strikes:
        for cp in ("C", "P"):
            rows.append({
                "symbol": f"{base}-X-{K:g}-{cp}-USDT", "base": base, "expiry_ms": expiry_ms,
                "strike": float(K), "opt_type": cp,
                "mark_price": float(black76(F, K, T, sigma, 1.0, cp)), "mark_iv": sigma,
                "bid1_price": 0.0, "ask1_price": 0.0, "bid1_iv": 0.0, "ask1_iv": 0.0,
                "index_price": F, "underlying_price": F, "open_interest": 1.0, "volume24h": 1.0,
                "delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0,
                "delivery_ms_exchange": expiry_ms, "tick_size": 0.01, "snapshot_ms": SNAP_MS,
            })
    return pd.DataFrame(rows)


def test_chain_quotes_recovers_the_parity_forward_and_the_volatility():
    q = chain_quotes(_chain(), "BTC")
    assert q["F"].nunique() == 1
    assert q["F"].iloc[0] == pytest.approx(100.0, rel=1e-8)
    assert q["df"].iloc[0] == pytest.approx(1.0, rel=1e-8)
    assert q["iv"].notna().all()
    assert np.allclose(q["iv"], 0.5, atol=1e-6)
    assert np.allclose(q["k"], np.log(q["K"] / 100.0))


def test_calibration_panel_collapses_calls_and_puts():
    p = calibration_panel(chain_quotes(_chain(), "BTC"), k_max=0.8)
    assert len(p) == 5
    assert (p["n_quotes"] == 2).all()
    assert p["iv_spread"].max() < 1e-6
    assert np.allclose(p["iv"], 0.5, atol=1e-6)


def test_calibration_panel_respects_the_moneyness_bound():
    q = chain_quotes(_chain(strikes=(80.0, 90.0, 100.0, 110.0, 120.0, 400.0)), "BTC")
    p = calibration_panel(q, k_max=0.8)
    assert p["K"].max() == 120.0
    assert p["k"].abs().max() <= 0.8


def test_calibration_panel_drops_the_expiry_week():
    q = chain_quotes(_chain(T=0.001), "BTC")
    assert calibration_panel(q).empty
