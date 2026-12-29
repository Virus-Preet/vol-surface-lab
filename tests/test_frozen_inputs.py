"""The pinned inputs themselves: digest, schema, and the numbers they must still yield.

``test_readme.py`` proves the README agrees with ``results/``; the other suites prove
the transforms on synthetic tapes whose answer is known in advance. None of them ever
opens ``data/frozen/``. That left the whole input layer unverified: a re-fetch that
renamed a column, switched ``opt_type`` from ``C``/``P`` to ``call``/``put``, or
interleaved two snapshot stamps inside one base would have kept this suite green
while ``run_all.py`` crashed or, worse, quietly priced ``T`` against the wrong clock.

Two kinds of check:

* **The pin** — each file matches the row count and SHA-256 in
  ``data/frozen/manifest.json``, its columns match what ``src/fetch_data.py`` writes,
  and the assumptions the analysis makes implicitly still hold.
* **The receipt** — the deterministic, fit-free part of the pipeline is re-run from
  the frozen files and reproduces the published counts and validation anchors in
  ``results/``. That is what turns "the pinned inputs are what the analysis reads, so
  nothing has to be downloaded" from a sentence into a checked claim.

Nothing here fits a surface, so the whole file costs about a second.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.analysis import _panel_summary
from src.signal import prepare_panel
from src.snapshot import MIN_T, calibration_panel, chain_quotes
from src.validation import forward_routes_check, snapshot_summary

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen"
RESULTS = ROOT / "results"

VOL = 100.0
K_MAX = 0.8                       # src/analysis.py: the quoted log-moneyness bound
MIN_VEGA_USD = 10.0               # src/analysis.py: the pre-registered vega floor

# The columns ``src/fetch_data.py`` writes into each frozen file. A re-fetch that
# adds or renames one is a deliberate act: the pin has to be updated in the same
# commit as the manifest digest, because every published artefact came from this
# exact schema.
CHAIN_COLUMNS = [
    "symbol", "base", "expiry_ms", "strike", "opt_type", "mark_price", "mark_iv",
    "bid1_price", "ask1_price", "bid1_iv", "ask1_iv", "index_price", "underlying_price",
    "open_interest", "volume24h", "delta", "gamma", "theta", "vega",
    "delivery_ms_exchange", "tick_size", "snapshot_ms",
]
PANEL_COLUMNS = [
    "date", "instrument", "base", "expiry_ms", "strike", "opt_type", "t_ref_ms",
    "t_day_ms", "T", "k", "F", "F_over_index", "forward_n", "forward_std", "ratio_pairs",
    "pairs_n", "index_vwap", "premium_vwap", "mark_vwap", "iv", "iv_mark",
    "iv_their_vwap", "iv_their_even", "iv_their_odd", "iv_even", "iv_odd", "n_even",
    "n_odd", "n_trades", "volume", "n_trades_day", "volume_day", "buy_share", "vega_usd",
]
FORWARD_COLUMNS = [
    "date", "expiry_ms", "T_group", "ratio", "forward_n", "forward_std", "ratio_pairs",
    "pairs_n",
]

# The subset each published number actually depends on, so a failure names the
# consumer rather than only the missing string.
CHAIN_NEEDED = ["base", "expiry_ms", "strike", "opt_type", "mark_price", "mark_iv",
                "index_price", "underlying_price", "open_interest", "volume24h",
                "snapshot_ms"]
PANEL_NEEDED = ["date", "instrument", "base", "expiry_ms", "strike", "opt_type",
                "t_ref_ms", "T", "k", "F", "index_vwap", "premium_vwap", "iv", "iv_mark",
                "iv_their_vwap", "iv_their_even", "iv_their_odd", "iv_even", "iv_odd",
                "n_trades", "n_trades_day", "buy_share", "vega_usd", "forward_n"]
FORWARD_NEEDED = ["date", "expiry_ms", "T_group", "ratio", "ratio_pairs", "pairs_n"]


def same(actual: float, expected: float, floor: float = 0.0) -> None:
    """A published float, re-derived.

    ``floor`` is an absolute tolerance, and it is needed because a few of these
    quantities are the residual of an identity rather than a measurement. The Bybit
    chain is internally consistent, so its call/put parity gap is zero in theory and
    ~1e-11 vol points in double precision, and the leading digit is libm noise: the
    published ETH parity p95 of 2.79e-11 came out as 1.48e-11 on Linux runners. A
    relative tolerance failed there on a difference six orders of magnitude below
    anything the README claims. Where the claim *is* size, size is what gets pinned.
    """
    assert actual == pytest.approx(expected, rel=1e-9, abs=max(1e-12, floor))


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((FROZEN / "manifest.json").read_text())


@pytest.fixture(scope="module")
def chain() -> pd.DataFrame:
    """Discovered the way ``src/analysis.py`` discovers it, not by hard-coding a name."""
    paths = sorted(FROZEN.glob("bybit_chain_*.parquet"))
    assert paths, "no frozen Bybit chain in data/frozen/"
    return pd.read_parquet(paths[-1])


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    return pd.read_parquet(FROZEN / "deribit_btc_daily.parquet")


@pytest.fixture(scope="module")
def snapshot_panel() -> pd.DataFrame:
    return pd.read_parquet(FROZEN / "deribit_btc_snapshot.parquet")


@pytest.fixture(scope="module")
def forwards() -> pd.DataFrame:
    return pd.read_parquet(FROZEN / "deribit_btc_forwards.parquet")


@pytest.fixture(scope="module")
def bybit(chain: pd.DataFrame) -> dict:
    """base -> (quotes, calibration panel) for the real snapshot, via the real code."""
    out = {}
    for base in sorted(chain["base"].unique()):
        quotes = chain_quotes(chain[chain["base"] == base].reset_index(drop=True), base)
        out[base] = (quotes, calibration_panel(quotes, k_max=K_MAX))
    return out


# --------------------------------------------------------------------------- #
# the pin
# --------------------------------------------------------------------------- #
def test_manifest_files_are_exactly_the_frozen_parquets(manifest: dict):
    on_disk = {p.name for p in FROZEN.glob("*.parquet")}
    assert set(manifest["files"]) == on_disk, (
        f"manifest lists {sorted(manifest['files'])}, disk has {sorted(on_disk)}")
    for name in sorted(on_disk):
        assert (FROZEN / name).stat().st_size > 0, f"{name} is empty"


def test_every_frozen_file_matches_its_manifest_digest(manifest: dict):
    for name, meta in sorted(manifest["files"].items()):
        blob = (FROZEN / name).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == meta["sha256"], (
            f"{name} no longer matches the digest the README and manifest publish")
        assert len(pd.read_parquet(FROZEN / name)) == meta["rows"], f"{name} row count"


def test_frozen_schemas_match_the_pin(chain, daily, snapshot_panel, forwards):
    for frame, columns, label in ((chain, CHAIN_COLUMNS, "bybit_chain"),
                                 (daily, PANEL_COLUMNS, "deribit_btc_daily"),
                                 (snapshot_panel, PANEL_COLUMNS, "deribit_btc_snapshot"),
                                 (forwards, FORWARD_COLUMNS, "deribit_btc_forwards")):
        assert list(frame.columns) == columns, (
            f"{label}.parquet schema drifted from the pin: "
            f"missing {sorted(set(columns) - set(frame.columns))}, "
            f"extra {sorted(set(frame.columns) - set(columns))}")


def test_the_columns_the_analysis_needs_are_present(chain, daily, snapshot_panel, forwards):
    readers = {
        "src/snapshot.py:chain_quotes": (chain, CHAIN_NEEDED),
        "src/validation.py:snapshot_summary": (chain, CHAIN_NEEDED),
        "src/signal.py:prepare_panel": (snapshot_panel, PANEL_NEEDED),
        "src/analysis.py:_panel_summary": (daily, PANEL_NEEDED),
        "src/validation.py:forward_routes_check": (forwards, FORWARD_NEEDED),
    }
    for consumer, (frame, needed) in readers.items():
        missing = [c for c in needed if c not in frame.columns]
        assert not missing, f"{consumer} needs {missing}, absent from the frozen file"


def test_the_frozen_files_satisfy_the_assumptions_the_code_makes(chain, daily,
                                                                snapshot_panel, forwards):
    # chain_quotes pivots on opt_type and indexes ["C"] and ["P"] directly.
    assert set(chain["opt_type"]) == {"C", "P"}
    assert set(chain["base"]) == {"BTC", "ETH"}
    # chain_quotes takes snapshot_ms from iloc[0] *after* filtering to one base, so a
    # second stamp inside a base would price that base's whole chain against a clock
    # that never saw it. Two stamps across bases (one per fetch) is fine; per base it is not.
    per_base = chain.groupby("base")["snapshot_ms"].nunique()
    assert (per_base == 1).all(), f"snapshot_ms not constant within a base: {per_base.to_dict()}"
    assert (chain["expiry_ms"] > chain["snapshot_ms"]).all(), "an expiry already passed"
    assert (chain["strike"] > 0).all() and (chain["mark_price"] >= 0).all()

    for frame, label in ((daily, "daily"), (snapshot_panel, "snapshot")):
        assert set(frame["opt_type"]) == {"C", "P"}, label
        assert set(frame["base"]) == {"BTC"}, label
        assert (frame["T"] > 0).all() and frame["T"].notna().all(), label
        assert frame["k"].notna().all() and (frame["k"].abs() <= 4.0).all(), label
        assert (frame["n_trades"] >= 1).all(), label
        assert (frame["n_trades"] <= frame["n_trades_day"]).all(), label
        assert (frame["vega_usd"] >= 0).all() and frame["vega_usd"].notna().all(), label
        assert frame["iv"].notna().all() and (frame["iv"] >= 0).all(), label
        assert (frame["F_over_index"] > 0).all(), label

    assert (forwards["pairs_n"] >= 0).all() and forwards["ratio"].notna().all()
    assert (forwards["T_group"] > 0).all()


def test_the_panel_window_matches_the_manifest(manifest: dict, daily: pd.DataFrame):
    window = manifest["deribit_BTC_window"]
    assert daily["date"].nunique() == window["days"]
    assert daily["date"].min() == f"{window['first_day'][:4]}-{window['first_day'][4:6]}-{window['first_day'][6:]}"
    assert daily["date"].max() == f"{window['last_day'][:4]}-{window['last_day'][4:6]}-{window['last_day'][6:]}"
    assert int(daily["n_trades"].sum()) == window["trades"]
    assert daily["instrument"].nunique() == window["instruments"]
    # The daily panel is every trade of the day, so its own count is the whole day's.
    assert int(daily["n_trades_day"].sum()) == window["trades"]


# --------------------------------------------------------------------------- #
# the receipt: frozen inputs -> published artefacts, with no download and no fit
# --------------------------------------------------------------------------- #
def test_the_bybit_chain_rebuilds_the_published_quote_counts(bybit: dict):
    ladder = pd.read_csv(RESULTS / "surface_fit.csv")
    for base in ("BTC", "ETH"):
        quotes, panel = bybit[base]
        row = ladder[ladder["base"] == base].iloc[0]
        assert len(panel) == int(row["n_obs"]), f"{base} calibration rows"
        assert panel["T"].nunique() == int(row["n_expiries"]), f"{base} expiries"
        assert len(quotes) > len(panel)
        assert panel["k"].abs().max() <= K_MAX and (panel["T"] >= MIN_T).all()


def test_the_snapshot_validation_anchors_rebuild_from_the_chain(chain, bybit: dict):
    published = json.loads((RESULTS / "snapshot_validation.json").read_text())
    for base in ("BTC", "ETH"):
        quotes, panel = bybit[base]
        got = snapshot_summary(quotes, panel, k_max=K_MAX)
        want = published[base]
        assert int(got["n_expiries_panel"]) == int(want["n_expiries_panel"])
        for key in ("df_min", "df_max", "max_abs_rel_diff_F_vs_underlying"):
            same(float(got[key]), float(want[key]))
        for field in want["iv_vs_mark_iv_panel"]:
            same(float(got["iv_vs_mark_iv_panel"][field]),
                 float(want["iv_vs_mark_iv_panel"][field]))   # 0.015 vol pts, real
        for field in want["call_put"]:
            # A parity gap under 1e-6 vol points is "zero": the README quotes 2.0e-12.
            same(float(got["call_put"][field]), float(want["call_put"][field]), floor=1e-6)
        assert got["df_min"] <= 1.0 <= got["df_max"], f"{base} discount factor must straddle 1"


def test_the_panel_tables_rebuild_from_the_frozen_panels(daily, snapshot_panel):
    published = json.loads((RESULTS / "trade_panel_summary.json").read_text())
    for name, frame in (("daily", daily), ("snapshot", snapshot_panel)):
        got = _panel_summary(frame, name, published["panels"][name]["window_hours"])
        want = published["panels"][name]
        for key in ("rows", "days", "instruments", "trades", "trades_full_day",
                    "rows_in_calibration_range"):
            assert int(got[key]) == int(want[key]), f"{name}.{key}"
        for key in ("first_day", "last_day"):
            assert str(got[key]) == str(want[key]), f"{name}.{key}"
        for check in ("forward_check", "call_put", "panel_iv_vs_theirs", "taker_bounce"):
            for field in want[check]:
                same(float(got[check][field]), float(want[check][field]))
        same(got["share_of_full_day_trades"], want["share_of_full_day_trades"])
        for bucket in want["F_over_index_by_maturity"]:
            same(got["F_over_index_by_maturity"][bucket],
                 want["F_over_index_by_maturity"][bucket])
        # The daily panel is every trade of the day; the snapshot one keeps only the
        # +/-2 h window, which is the trade the README reports as a dropped share.
        if name == "daily":
            assert got["share_of_full_day_trades"] == pytest.approx(1.0)
        else:
            assert got["share_of_full_day_trades"] < 1.0


def test_the_forward_routes_rebuild_from_the_frozen_file(forwards: pd.DataFrame):
    published = json.loads((RESULTS / "trade_panel_summary.json").read_text())["forward_routes"]
    got = forward_routes_check(forwards)
    for field in ("groups_compared", "median_pairs", "median_diff_bps", "corr"):
        same(float(got[field]), float(published[field]))
    assert sorted(got["by_maturity"]) == sorted(published["by_maturity"])
    for bucket in published["by_maturity"]:
        for field in published["by_maturity"][bucket]:
            same(float(got["by_maturity"][bucket][field]),
                 float(published["by_maturity"][bucket][field]))


def test_the_signal_frame_rebuilds_from_the_frozen_panels(daily, snapshot_panel):
    published = json.loads((RESULTS / "signal_summary.json").read_text())
    frame = prepare_panel(snapshot_panel, measure="iv", min_trades=1,
                          min_vega_usd=MIN_VEGA_USD)
    want = published["frame"]
    assert len(frame) == int(want["rows"])
    assert frame["date"].nunique() == int(want["days"])
    assert frame["group"].nunique() == int(want["groups"])
    assert float(frame["vega_usd"].min()) >= MIN_VEGA_USD
    assert frame["y"].notna().all()
    # The daily row of the sensitivity table is the same screen on the other panel.
    daily_row = [r for r in published["sensitivity"] if r["panel"] == "daily"][0]
    assert len(prepare_panel(daily, measure="iv", min_trades=1,
                             min_vega_usd=MIN_VEGA_USD)) == int(daily_row["rows"])


def test_the_density_curves_artifact_is_readable_and_complete():
    """``results/density_curves.parquet`` is a committed artefact that no test opened.

    ``A4`` tags a release from these files, so a truncated parquet must fail here,
    not in a reviewer's download. Note what this file is *not*: ``src/analysis.py``
    keeps only strikes in ``(0.4F, 2.5F)``, so integrating ``q`` over it gives a mass
    as low as 0.87, while the README's 0.99945--1.00000 comes from
    ``density_diagnostics.csv`` on the full 24,001-point grid. Do not re-derive the
    published mass from this file.
    """
    curves = pd.read_parquet(RESULTS / "density_curves.parquet")
    assert list(curves.columns) == ["base", "model", "T", "K", "q", "q_flat"]
    assert len(curves) == 161_260
    assert curves[["q", "q_flat"]].isna().sum().sum() == 0
    # The arbitrage-free claim: the model density is strictly positive everywhere it
    # is published. The flat lognormal reference is not — it underflows to exactly 0
    # in the wings, which is the tail asymmetry the README's table is about.
    assert (curves["q"] > 0).all(), f"model density reached {curves['q'].min()}"
    assert (curves["q_flat"] >= 0).all()
    zeros = int((curves["q_flat"] == 0).sum())
    assert 0 < zeros < len(curves) / 20, f"{zeros} flat-vol underflow rows"

    groups = curves.groupby(["base", "model"]).size()
    assert len(groups) == 4 and groups.nunique() == 1
    assert {(b, m) for b, m in groups.index} == {
        (b, m) for b in ("BTC", "ETH") for m in ("ssvi_surface", "svi_slice")}
    diag = pd.read_csv(RESULTS / "density_diagnostics.csv")
    assert set(curves["T"]) == set(diag["T"])
    assert len(diag) == 2 * curves["T"].nunique() == 44
