"""Bybit chain snapshot -> calibration panel.

The exchange quotes a mark price and a mark implied volatility for every
contract.  This module rebuilds the panel the way the rest of the lab sees it:
the forward for each expiry comes from put-call parity on the exchange's own
mark prices, and the implied volatility is inverted by this lab from the mark
price at that forward.  The exchange's ``markIv`` is carried along only as a
cross-check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.black import YEAR_MS, iv_from_price, parity_forward

MIN_T = 1.0 / 365.0
IV_LO, IV_HI = 0.02, 5.0


def chain_quotes(chain: pd.DataFrame, base: str) -> pd.DataFrame:
    """One row per contract, with the parity forward and this lab's implied vol."""
    snap = int(chain["snapshot_ms"].iloc[0])
    g = chain[chain["base"] == base]
    rows = []
    for _, e in g.groupby("expiry_ms"):
        T = float((e["expiry_ms"].iloc[0] - snap) / YEAR_MS)
        piv = e.pivot_table(index="strike", columns="opt_type", values="mark_price").dropna()
        piv = piv[(piv["C"] > 0) & (piv["P"] > 0)]
        if len(piv) < 3:
            continue
        F, df = parity_forward(piv.index.to_numpy(float), (piv["C"] - piv["P"]).to_numpy())
        for _, r in e.iterrows():
            rows.append({
                "base": base, "expiry_ms": int(r["expiry_ms"]), "snapshot_ms": snap,
                "T": T, "F": F, "df": df, "K": float(r["strike"]), "cp": r["opt_type"],
                "k": float(np.log(r["strike"] / F)),
                "mark_price": float(r["mark_price"]), "mark_iv": float(r["mark_iv"]),
                "iv": iv_from_price(r["mark_price"], F, r["strike"], T, df, r["opt_type"]),
                "underlying_price": float(r["underlying_price"]),
                "index_price": float(r["index_price"]),
                "open_interest": float(r["open_interest"]),
                "volume24h": float(r["volume24h"]),
            })
    return pd.DataFrame(rows)


def calibration_panel(quotes: pd.DataFrame, k_max: float = 0.8) -> pd.DataFrame:
    """One row per (expiry, strike): the call and put implied vols averaged.

    ``k_max`` bounds the log-moneyness actually quoted with a two-sided price;
    the surface is fitted there and extrapolated outside it, which is why the
    arbitrage checks are reported on a wider grid than the fit.
    """
    d = quotes[(quotes["T"] >= MIN_T) & quotes["iv"].notna()
               & (quotes["iv"] > IV_LO) & (quotes["iv"] < IV_HI)
               & (quotes["k"].abs() <= k_max)]
    out = (d.groupby(["T", "K"], as_index=False)
             .agg(F=("F", "first"), df=("df", "first"), k=("k", "first"),
                  iv=("iv", "mean"), mark_iv=("mark_iv", "mean"),
                  iv_spread=("iv", lambda x: float(x.max() - x.min())),
                  n_quotes=("iv", "size"), open_interest=("open_interest", "sum")))
    return out.sort_values(["T", "K"]).reset_index(drop=True)
