"""Every number the README quotes, re-derived from the artefacts in ``results/``.

The README is only allowed to state what an artefact says. Each test below
rebuilds the formatted string from the artefact and asserts that the string is
present in ``README.md``, so a stale number fails the suite instead of being
published. Unicode minus signs in the README are normalised to ASCII first.

The last group checks the README's claims about the repository itself: every path
it quotes is committed, the layout block names every module that ships, and the
test-count badge is what pytest actually collects.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
README_RAW = (ROOT / "README.md").read_text().replace("\u2212", "-")
README = re.sub(r"\s+", " ", README_RAW)          # the file is hard-wrapped at ~80 columns

DAYS = 365.25
K_LO, K_HI = math.log(0.8), math.log(1.25)
FOOTNOTE = ("\u2020 the 0.8F and 1.25F thresholds lie outside the quoted strike range at these "
            "tenors, so those rows are the fitted wings extrapolated, not market quotes.")


def sci(x: float, dp: int) -> str:
    """Scientific notation without the padded exponent: 6.95e-04 -> ``6.95e-4``."""
    mant, exp = f"{x:.{dp}e}".split("e")
    return f"{mant}e{exp[0]}{int(exp[1:])}"


def pct(x: float) -> str:
    """A fraction as a percentage: four decimals, or scientific below 0.001 %."""
    v = x * 100.0
    return f"{v:.4f}%" if v >= 1e-3 else f"{sci(v, 2)}%"


def ratio(a: float, b: float) -> str:
    r = a / b
    if r >= 1e4:
        return f"{sci(r, 2)}\u00d7"
    if r >= 100.0:
        return f"{r:,.0f}\u00d7"
    return f"{r:.2f}\u00d7"


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


MANIFEST = json.loads((ROOT / "data" / "frozen" / "manifest.json").read_text())
PANEL = load_json("trade_panel_summary.json")
SNAP = load_json("snapshot_validation.json")
DENSITY = load_json("density_summary.json")
SIGNAL = load_json("signal_summary.json")
LADDER = load_csv("surface_fit.csv")
DIAG = load_csv("density_diagnostics.csv")
BENCH = load_csv("signal_benchmarks.csv").set_index("benchmark")
SENS = load_csv("signal_sensitivity.csv")
GRID = load_csv("signal_grid.csv")
DECILES = load_csv("signal_deciles.csv")


# --------------------------------------------------------------------------- #
def test_pinned_data_files_are_the_ones_the_readme_lists():
    for name in ("bybit_chain_20261226.parquet", "deribit_btc_daily.parquet",
                 "deribit_btc_forwards.parquet", "deribit_btc_snapshot.parquet"):
        meta = MANIFEST["files"][name]
        assert f"| `{name}` | {meta['rows']:,} | `{meta['sha256'][:12]}` |" in README
    assert f"fetched {MANIFEST['fetched_utc']}" in README

    daily = PANEL["panels"]["daily"]
    assert f"{daily['first_day']} to {daily['last_day']}" in README
    assert f"{daily['days']} days, {daily['trades']:,} trades, {daily['instruments']:,} instruments" \
        in README


def test_surface_ladder_table():
    assert len(LADDER) == 6
    for _, r in LADDER.iterrows():
        assert bool(r["butterfly_free"]) and bool(r["calendar_free"])
        assert r["g_min"] > 0.0
        assert (f"| {r['base']} | {r['model']} | {int(r['n_params'])} | {int(r['n_obs'])} | "
                f"{r['rmse_vol_pts']:.4f} | {r['g_min']:.4f} | {sci(r['calendar_min_dw'], 2)} |"
                ) in README

    btc = LADDER[LADDER["base"] == "BTC"].set_index("model")["rmse_vol_pts"]
    assert f"{btc['ssvi_surface']:.4f} vol points of RMSE on BTC" in README
    assert f"{btc['ssvi_surface'] - btc['svi_slice']:.2f} vol points of RMSE on BTC" in README


def test_density_headline_numbers():
    worst = max(v["max_rel_repricing_error"] for v in DENSITY.values())
    assert f"relative error of {sci(worst, 2)}" in README
    assert f"(BTC {sci(DENSITY['BTC']['max_rel_repricing_error'], 2)}, " \
           f"ETH {sci(DENSITY['ETH']['max_rel_repricing_error'], 2)})" in README

    for base in ("BTC", "ETH"):
        lo, hi = DENSITY[base]["mass_range"]
        assert f"{lo:.5f}\u2013{hi:.5f}" in README
    assert (f"up to {DENSITY['BTC']['max_abs_wing_gap_vol_pts']:.2f} vol points (BTC) and "
            f"{DENSITY['ETH']['max_abs_wing_gap_vol_pts']:.2f} (ETH)") in README
    assert f"inherits up to {DENSITY['BTC']['max_abs_wing_gap_vol_pts']:.2f} vol points of " \
           f"wing misfit" in README

    assert (DIAG["min_density_in_range"] > 0.0).all()
    assert {f"{v:.4f}" for v in DIAG["mean_over_F"]} == {"1.0000"}
    assert "the mean equals the forward to 1.0000" in README

    gaps = {}
    for base in ("BTC", "ETH"):
        sl = DIAG[(DIAG["base"] == base) & (DIAG["model"] == "svi_slice")]
        gaps[base] = sl[["wing_gap_lo_vol_pts", "wing_gap_hi_vol_pts"]].abs().to_numpy().max()
    assert (f"wing gap of at most {gaps['BTC']:.3f} (BTC) and {gaps['ETH']:.3f} (ETH)") \
        in README


def test_density_tail_table():
    rows = DIAG[(DIAG["base"] == "BTC") & (DIAG["model"] == "ssvi_surface")].sort_values("T")
    assert len(rows) == 11
    marked = 0
    for _, r in rows.iterrows():
        mark = "\u2020" if (r["k_wing_lo"] > K_LO or r["k_wing_hi"] < K_HI) else ""
        marked += bool(mark)
        assert (f"| {r['T'] * DAYS:.2f}{mark} | {pct(r['rnd_below_0.8x'])} | "
                f"{pct(r['flat_below_0.8x'])} | {ratio(r['rnd_below_0.8x'], r['flat_below_0.8x'])} | "
                f"{pct(r['rnd_above_1.25x'])} | {pct(r['flat_above_1.25x'])} | "
                f"{ratio(r['rnd_above_1.25x'], r['flat_above_1.25x'])} |") in README
    assert marked == 3
    assert FOOTNOTE in README


def test_panel_window_table():
    d, s = PANEL["panels"]["daily"], PANEL["panels"]["snapshot"]
    assert (f"| call/put gap at the same strike, median | {d['call_put']['median_vol_pts']:.3f} "
            f"vol pts | {s['call_put']['median_vol_pts']:.3f} vol pts |") in README
    assert (f"| forward routes, correlation | {d['forward_check']['corr']:.3f} | "
            f"{s['forward_check']['corr']:.3f} |") in README
    assert (f"| forward routes, median difference | {d['forward_check']['median_diff_bps']:+.2f} "
            f"bps | {s['forward_check']['median_diff_bps']:+.2f} bps |") in README
    assert (f"| taker round trip | {d['taker_bounce']['round_trip_vol_pts']:.3f} vol pts | "
            f"{s['taker_bounce']['round_trip_vol_pts']:.3f} vol pts |") in README

    drift = PANEL["intraday_drift"]
    assert f"{drift['median_sd_vol_pts']:.3f} vol points over {drift['groups']} groups" in README
    assert f"({drift['by_maturity']['0-7d']['median_sd_vol_pts']:.3f} at 0" in README

    fwd = PANEL["forward_routes"]
    assert f"{fwd['groups_compared']} groups with a correlation of {fwd['corr']:.3f}" in README
    assert f"median difference of {fwd['median_diff_bps']:+.1f} bps" in README
    assert f"{fwd['by_maturity']['0-7d']['median_diff_bps']:+.2f} bps" in README
    assert f"{fwd['by_maturity']['180-400d']['median_diff_bps']:+.1f} bps" in README

    dropped = 1.0 - s["share_of_full_day_trades"]
    assert f"{dropped * 100:.1f} % of the day's trades are dropped" in README
    ratios = s["F_over_index_by_maturity"]
    assert f"{ratios['0-7d']:.4f} at 0" in README
    assert f"{ratios['180-400d']:.4f} beyond 180" in README


def test_signal_frame_and_benchmark_table():
    frame = SIGNAL["frame"]
    assert f"{frame['rows']:,} rows over {frame['days']} days and {frame['groups']} " in README
    assert len(BENCH) == 3
    for name, r in BENCH.iterrows():
        assert (f"| {name} | {r['oof_rmse_vol_pts']:.3f} | {r['insample_rmse_vol_pts']:.3f} | "
                f"{r['reliability']:.4f} | {r['phi']:.4f} | {r['t_nw']:.2f} |") in README

    head = BENCH.loc[SIGNAL["headline"]["benchmark"]]
    assert f"{int(head['n_pairs']):,} pairs over {int(head['n_days'])} days" in README
    assert f"\u03c6 = {head['phi']:.4f} (t = {head['t_nw']:.2f}, p = {head['p_nw']:.1e})" in README
    assert f"pooled slope {head['phi_pooled']:.4f} (t = {head['t_pooled']:.2f})" in README
    assert (f"mean rank correlation {head['mean_rank_corr']:.4f} "
            f"(t = {head['t_nw_rank_corr']:.2f})") in README
    assert f"reliability-corrected slope of {head['phi_corrected']:.4f}" in README
    assert (f"true standard deviation is {head['sd_true_vol_pts']:.3f} vol points against a "
            f"measured taker round trip of {head['round_trip_vol_pts']:.4f}") in README
    assert (f"a ratio of {head['sd_true_over_cost']:.2f} "
            f"({head['sd_true_robust_over_cost']:.2f} on the MAD-robust version)") in README

    d1 = DECILES[DECILES["horizon"] == 1].sort_values("bin")
    lo, hi = d1.iloc[0], d1.iloc[-1]
    assert (f"{abs(lo['mean_r0_vol_pts'] - lo['mean_r1_vol_pts']):.3f} vol points "
            f"(cheapest decile, {lo['mean_r0_vol_pts']:.3f} to {lo['mean_r1_vol_pts']:.3f})") \
        in README
    assert (f"{abs(hi['mean_r0_vol_pts'] - hi['mean_r1_vol_pts']):.3f} vol points "
            f"(richest decile, {hi['mean_r0_vol_pts']:.3f} to {hi['mean_r1_vol_pts']:.3f})") \
        in README

    svi = BENCH.loc["svi_slice"]
    assert (f"the median absolute error is {svi['oof_median_abs_vol_pts']:.3f} and the "
            f"99th percentile {svi['oof_p99_abs_vol_pts']:.3f}") in README


def test_vega_floor_sensitivity_table():
    order = [("snapshot", 0.0), ("snapshot", 3.0), ("snapshot", 10.0), ("snapshot", 30.0),
             ("daily", 10.0)]
    assert len(SENS) == len(order)
    for panel, floor in order:
        r = SENS[(SENS["panel"] == panel) & (SENS["min_vega_usd"] == floor)]
        assert len(r) == 1
        r = r.iloc[0]
        assert (f"| {panel} | {r['min_vega_usd']:g} | {int(r['rows']):,} | "
                f"{r['reliability']:.4f} | {r['phi']:.4f} | {r['t_nw']:.2f} | "
                f"{r['phi_corrected']:.4f} | {r['cost_round_trip_vol_pts']:.4f} | "
                f"{r['sd_true_over_cost']:.2f} |") in README
        assert r["round_trip_vol_pts"] == r["cost_round_trip_vol_pts"]

    unscreened = SENS[(SENS["panel"] == "snapshot") & (SENS["min_vega_usd"] == 0.0)].iloc[0]
    assert f"corrected slope is {unscreened['phi_corrected']:.4f}" in README
    assert unscreened["phi_corrected"] > 1.0


def test_multiple_testing_counts_and_joint_bootstrap():
    m = len(GRID)
    assert m == SIGNAL["grid_rows"] == SIGNAL["joint"]["n_variants"] == 60
    nw = int((GRID["p_nw"] < 0.05).sum())
    bh = int((GRID["p_bh"] < 0.05).sum())
    by = int((GRID["p_by"] < 0.05).sum())
    holm = int((GRID["p_holm"] < 0.05).sum())
    bonf = int((GRID["p_bonf"] < 0.05).sum())
    assert holm == bonf
    assert f"Of the {m} variants, {nw} have a Newey-West p below 0.05" in README
    assert f"{bh} survive Benjamini-Hochberg, {by} Benjamini-Yekutieli, and {holm} survive both" \
        in README
    assert f"{by} of {m} variants survive Benjamini-Yekutieli" in README

    joint = SIGNAL["joint"]
    assert joint["max_t_obs"] == pytest.approx(float(GRID["t_boot"].max()))
    assert "largest *plain* t-statistic in the grid" in README
    assert (f"is {joint['max_t_obs']:.2f} against a 95 % threshold of "
            f"{joint['threshold_95']:.2f}") in README
    assert f"with p = {joint['p_max']:.4f}" in README
    assert f"largest Newey-West t is {GRID['t_nw'].max():.2f}" in README
    assert joint["max_t_obs"] > joint["threshold_95"]


def test_top_of_readme_summary():
    btc = LADDER[(LADDER["base"] == "BTC") & (LADDER["model"] == "ssvi_surface")].iloc[0]
    assert (f"{int(btc['n_params'])} parameters, RMSE {btc['rmse_vol_pts']:.4f} vol pts (BTC), "
            f"butterfly- and calendar-clean") in README
    worst = max(v["max_rel_repricing_error"] for v in DENSITY.values())
    lo, hi = DENSITY["BTC"]["mass_range"]
    assert f"reprices to {sci(worst, 2)}; mass {lo:.5f}\u2013{hi:.5f}; mean/forward 1.0000" \
        in README
    daily, iv = PANEL["panels"]["daily"], PANEL["trade_iv_check"]
    assert (f"{daily['trades']:,} trades over {daily['days']} days; the exchange's own IV "
            f"reproduced to a median {iv['median_vol_pts']:.3f} vol pts") in README
    head = BENCH.loc[SIGNAL["headline"]["benchmark"]]
    by = int((GRID["p_by"] < 0.05).sum())
    assert (f"\u03c6 = {head['phi']:.4f} per day (t = {head['t_nw']:.2f}), reliability "
            f"{head['reliability']:.4f}, {by} of {len(GRID)} variants survive "
            f"Benjamini-Yekutieli") in README
    assert f"daily coefficient of {head['phi']:.4f} (t = {head['t_nw']:.2f})" in README


def test_vega_floor_is_where_the_noise_falls_below_one_vol_point():
    noise = load_csv("noise_floor.csv")
    d = noise[(noise["panel"] == "snapshot") & (noise["by"] == "vega_bucket")].sort_values(
        "median_vega_usd")
    first = d[d["sd_meas_vol_pts"] < 1.0].iloc[0]
    floor = SIGNAL["frame"]["min_vega_usd"]
    assert float(first["bucket"].split("(")[1].split(",")[0]) == floor
    assert f"USD {floor:g} per vol point" in README
    assert "the split-half measurement noise falls below one vol point" in README


def test_validation_anchors():
    iv = PANEL["trade_iv_check"]
    assert f"Inverting all {iv['n_inverted']:,} invertible" in README
    assert f"({iv['share_inverted'] * 100:.2f} % of {iv['n_trades']:,})" in README
    assert (f"to a median {iv['median_vol_pts']:.3f} vol points (95th percentile "
            f"{iv['p95_vol_pts']:.3f})") in README
    by_mat = list(iv["median_vol_pts_by_maturity"].values())
    assert f"{by_mat[0]:.3f} vol points below 7 days" in README
    assert f"{by_mat[-1]:.3f} beyond 180 days" in README

    btc = SNAP["BTC"]
    mark = btc["iv_vs_mark_iv_panel"]
    assert (f"mark IV to a median {mark['median_vol_pts']:.3f} vol points (maximum "
            f"{mark['max_vol_pts']:.3f})") in README
    assert f"parity gap is {sci(btc['call_put']['median_vol_pts'], 1)} vol points" in README
    df_err = max(abs(btc["df_max"] - 1.0), abs(btc["df_min"] - 1.0))
    assert f"discount factor is 1 to {sci(df_err, 0)}" in README
    assert f"forward matches the underlying to {sci(btc['max_abs_rel_diff_F_vs_underlying'], 1)}" \
        in README

    tape = PANEL["panels"]["snapshot"]["panel_iv_vs_theirs"]
    assert (f"median {tape['median_vol_pts']:.3f} vol points over {tape['n']:,} rows") in README

    fwd = PANEL["forward_routes"]
    assert f"Correlation {fwd['corr']:.3f} over {fwd['groups_compared']} groups" in README
    worst = max(v["max_rel_repricing_error"] for v in DENSITY.values())
    assert f"Repricing error {sci(worst, 2)}" in README


# --------------------------------------------------------------------------- #
# what the README claims about the repository itself
# --------------------------------------------------------------------------- #
EXTENSIONS = ("py", "json", "csv", "parquet", "png", "md", "txt", "yml", "yaml", "ipynb")

# Absolute URLs are removed before path extraction, and the pattern stops at ``)``,
# ``>``, ``]`` and whitespace so stripping a badge URL cannot also swallow the
# relative target that follows it: ``[![License: MIT](https://...svg)](LICENSE)``.
_NO_URL = re.sub(r"\b\w+://[^\s)<>\]]+", " ", README_RAW)
_FILE = re.compile(r"(?<![\w./-])((?:[\w.-]+/)*[\w.-]+\.(?:" + "|".join(EXTENSIONS)
                   + r"))(?![\w./-])")
_DIR = re.compile(r"(?<![\w./-])((?:[\w.-]+/)+)(?![\w./-])")
_LINK = re.compile(r"\]\(([\w./-]+)\)")


def _tracked() -> set[str]:
    run = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, "git ls-files failed; run the suite inside a clone"
    return set(run.stdout.split())


def _ignored(path: str) -> bool:
    return subprocess.run(["git", "check-ignore", "-q", "--", path], cwd=ROOT).returncode == 0


def test_every_path_the_readme_quotes_is_committed():
    """The README may only point at files the repository actually ships.

    The first version of this check scanned only ``results/``, ``figures/`` and
    ``data/``, so it could not see a typo in ``src/ssvi.py``, a renamed module, or a
    link to a file that exists only on the author's machine. Every path-shaped token
    in the README is now resolved against ``git ls-files``.
    """
    tracked = _tracked()
    by_base: dict[str, list[str]] = {}
    for path in sorted(tracked):
        by_base.setdefault(Path(path).name, []).append(path)

    quoted = set(_FILE.findall(_NO_URL)) | set(_LINK.findall(_NO_URL))
    assert len(quoted) >= 25, f"only {len(quoted)} quoted paths found; the extractor broke"
    for token in sorted(quoted):
        if token.endswith("/"):
            continue
        # A bare name is how the data table lists the frozen files; it has to be
        # unambiguous, otherwise the README is pointing at nothing in particular.
        hits = [token] if "/" in token else by_base.get(token, [])
        assert len(hits) == 1, f"`{token}` matches {len(hits)} tracked files, not 1"
        assert hits[0] in tracked, f"`{token}` is quoted but not committed"


def test_every_directory_the_readme_quotes_ships_or_is_ignored():
    """A quoted directory either holds committed files or is deliberately ignored.

    ``data/raw/`` is the one exception the README states outright: it is the
    re-fetchable response cache, and its absence is what makes a clean clone work.
    """
    tracked = _tracked()
    dirs = {d for d in _DIR.findall(_NO_URL) if d.count("/") <= 2}
    assert dirs, "no quoted directories found; the extractor broke"
    for name in sorted(dirs):
        if (ROOT / name).is_dir():
            assert any(t.startswith(name) for t in tracked), f"`{name}` holds no committed file"
        else:
            assert _ignored(name), f"`{name}` is quoted, absent, and not git-ignored"


def test_the_layout_block_lists_every_module_that_ships():
    """Both directions: a ``src/`` module the README forgot, or one it invented."""
    block = re.search(r"## Repository layout\n\n```(.*?)```", README_RAW, re.S)
    assert block, "the Repository layout section is gone"
    listed = {m for m in re.findall(r"^\s*([\w./-]+\.py)", block.group(1), re.M)
              if m.startswith("src/")}
    shipped = {t for t in _tracked() if t.startswith("src/") and t.endswith(".py")}
    # __init__.py is an empty package marker with no role to describe.
    assert shipped - {"src/__init__.py"} == listed, (
        f"unlisted {sorted(shipped - listed)}, not in src {sorted(listed - shipped)}")


def test_the_ci_badge_points_at_a_committed_workflow():
    names = set(re.findall(r"actions/workflows/([^/]+)/badge\.svg", README_RAW))
    assert names == {"ci.yml"}, f"README badges cover {sorted(names)}"
    for name in names:
        assert f".github/workflows/{name}" in _tracked(), f"{name} is not committed"


def test_the_test_count_badge_matches_what_pytest_collects():
    """The badge states a count no artefact carried, and it is easy to forget.

    Counting ``def test_`` would drift out of agreement with pytest the moment anyone
    adds ``@pytest.mark.parametrize``, so the number is checked against pytest's own
    collection. ``--collect-only`` executes nothing, so this cannot recurse.
    """
    alt = re.search(r"\[!\[(\d+) tests\]", README_RAW)
    url = re.search(r"badge/tests-(\d+)%20passing", README_RAW)
    assert alt and url, "the test-count badge is gone from the README"
    run = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-2000:] or run.stderr[-2000:]
    collected = sum(1 for line in run.stdout.splitlines() if "::" in line)
    assert alt.group(1) == url.group(1), "the badge's alt text and its URL disagree"
    assert alt.group(1) == str(collected), (
        f"the README claims {alt.group(1)} tests, pytest collects {collected}")
