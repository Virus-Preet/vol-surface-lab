"""Six figures, drawn only from ``results/`` and the frozen chain snapshot.

Every panel reads an artefact the analysis wrote, so a figure can never disagree
with the number the README quotes; the only recomputation here is the fitted
surface evaluated on a plotting grid, from the parameters in
``results/surface_params.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.snapshot import calibration_panel, chain_quotes  # noqa: E402
from src.ssvi import SSVIFit, durrleman_g, total_variance  # noqa: E402
from src.svi import svi_g, svi_w  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "data" / "frozen"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
VOL = 100.0
K_MAX = 0.8
DAYS = 365.25

SURFACE_C, SLICE_C, SVI_C, FLAT_C = "#1f4e79", "#c2571a", "#2e7d32", "#7a7a7a"

STYLE = {
    "figure.dpi": 140, "savefig.dpi": 200, "font.size": 9,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.constrained_layout.use": True, "savefig.bbox": "tight",
}


def _chain() -> pd.DataFrame:
    return pd.read_parquet(sorted(FROZEN.glob("bybit_chain_*.parquet"))[-1])


def _quotes(base: str, chain: pd.DataFrame | None = None) -> pd.DataFrame:
    chain = _chain() if chain is None else chain
    return calibration_panel(chain_quotes(chain[chain["base"] == base].reset_index(drop=True), base),
                             k_max=K_MAX)


def _fit(base: str) -> SSVIFit:
    p = json.loads((RESULTS / "surface_params.json").read_text())[base]["surface"]
    return SSVIFit(T=np.asarray(p["T"], float), theta=np.asarray(p["theta"], float),
                   rho=float(p["rho"]), eta=float(p["eta"]), gamma=float(p["gamma"]),
                   rmse=float(p["rmse"]), mae=float(p["mae"]), n_obs=int(p["n_obs"]))


def _params(base: str) -> dict:
    return json.loads((RESULTS / "surface_params.json").read_text())[base]


def _save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def fig_surface() -> Path:
    """The fitted SSVI surface with the quotes it was fitted to."""
    chain = _chain()
    fig = plt.figure(figsize=(11.5, 4.8))
    for i, base in enumerate(("BTC", "ETH")):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        fit, q = _fit(base), _quotes(base, chain)
        span = q.groupby("T")["k"].agg(["min", "max"]).sort_index()
        t = np.geomspace(fit.T.min(), fit.T.max(), 60)
        klo = np.interp(t, span.index.to_numpy(float), span["min"].to_numpy(float))
        khi = np.interp(t, span.index.to_numpy(float), span["max"].to_numpy(float))
        u = np.linspace(0.0, 1.0, 121)
        K = klo[:, None] + (khi - klo)[:, None] * u[None, :]
        TT = np.repeat(t[:, None], u.size, axis=1)
        iv = fit.iv(K, TT) * VOL
        ax.plot_surface(K, TT * DAYS, iv, cmap="viridis", linewidth=0, antialiased=True,
                        alpha=0.88, rstride=1, cstride=1)
        ax.scatter(q["k"], q["T"] * DAYS, q["iv"] * VOL, s=7, c="black", depthshade=False)
        ax.set_zlim(float(min(iv.min(), q["iv"].min() * VOL)) * 0.98,
                    float(max(iv.max(), q["iv"].max() * VOL)) * 1.02)
        ax.set_xlabel("log-moneyness $k$", labelpad=2)
        ax.set_ylabel("days to expiry", labelpad=2)
        ax.set_zlabel("implied vol (%)", labelpad=2)
        ax.view_init(elev=24, azim=-128)
        ax.set_title(f"{base}: SSVI surface, {len(q)} quotes, "
                     f"RMSE {fit.rmse * VOL:.2f} vol pts")
    return _save(fig, "fig01_surface.png")


def fig_smiles() -> Path:
    """Every BTC expiry with the three fits of the ladder."""
    params = _params("BTC")
    fit, q = _fit("BTC"), _quotes("BTC")
    ss = sorted(params["ssvi_slices"], key=lambda d: d["T"])
    svi = sorted(params["svi_slices"], key=lambda d: d["T"])
    ladder = pd.read_csv(RESULTS / "surface_fit.csv").set_index(["base", "model"])

    expiries = np.unique(q["T"].to_numpy(float))
    n = len(expiries)
    cols = 4
    rows = int(np.ceil((n + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.0 * rows), sharex=True)
    flat = axes.ravel()
    for ax, t in zip(flat, expiries):
        sub = q[q["T"] == t]
        kk = np.linspace(sub["k"].min(), sub["k"].max(), 200)
        ax.plot(kk, fit.iv(kk, t) * VOL, color=SURFACE_C, lw=1.7, label="SSVI surface")
        a = ss[int(np.argmin(np.abs([d["T"] for d in ss] - t)))]
        ax.plot(kk, np.sqrt(total_variance(kk, a["theta"], a["rho"], a["eta"], 0.0) / t) * VOL,
                color=SLICE_C, lw=1.4, ls="--", label="SSVI slice")
        b = svi[int(np.argmin(np.abs([d["T"] for d in svi] - t)))]
        ax.plot(kk, np.sqrt(svi_w(kk, b["a"], b["b"], b["rho"], b["m"], b["s"]) / t) * VOL,
                color=SVI_C, lw=1.4, ls=":", label="SVI slice")
        ax.scatter(sub["k"], sub["iv"] * VOL, s=13, c="black", zorder=3, label="quotes")
        ax.set_title(f"{t * DAYS:.0f} days, {len(sub)} strikes")
        ax.set_ylabel("implied vol (%)")
    for ax in flat[n:]:
        ax.axis("off")
    ax = flat[n]
    handles, labels = flat[0].get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper left", fontsize=9)
    txt = "\n".join(
        f"{m}: RMSE {ladder.loc[('BTC', m), 'rmse_vol_pts']:.4f} vol pts, "
        f"{int(ladder.loc[('BTC', m), 'n_params'])} params"
        for m in ("ssvi_surface", "ssvi_slice", "svi_slice"))
    ax.text(0.02, 0.42, "BTC fit ladder\n" + txt, fontsize=9, va="top", transform=ax.transAxes)
    for ax in flat[-cols:]:
        ax.set_xlabel("log-moneyness $k$")
    return _save(fig, "fig02_smiles.png")


def fig_arbitrage() -> Path:
    """Durrleman's butterfly function and the worst value of each fit."""
    params = _params("BTC")
    fit = _fit("BTC")
    rep = params["arbitrage"]
    lo, hi, n_grid = rep["k_grid"]
    grid = np.linspace(float(lo), float(hi), int(n_grid))
    per = pd.read_csv(RESULTS / "arbitrage_per_expiry.csv")
    per = per[per["base"] == "BTC"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cmap = plt.get_cmap("viridis")
    for j, t in enumerate(fit.T):
        g = durrleman_g(grid, fit.theta[j], fit.rho, fit.eta, fit.gamma)
        ax.plot(grid, g, color=cmap(j / max(len(fit.T) - 1, 1)), lw=1.3,
                label=f"{t * DAYS:.0f} d" if j % 3 == 0 else None)
    ax.axhline(0.0, color="crimson", lw=1.2)
    ax.set_xlabel("log-moneyness $k$")
    ax.set_ylabel(r"$g(k)$")
    ax.set_title("BTC surface: butterfly function per expiry")
    ax.legend(title="expiry", ncol=2)
    worst = int(np.argmin(rep["g_min_per_expiry"]))
    ax.text(0.02, 0.06, f"min $g$ = {rep['g_min']:.4f} at $k$ = "
                        f"{rep['g_min_k_per_expiry'][worst]:.2f} "
                        f"({fit.T[worst] * DAYS:.0f} d)\n"
                        f"(zero would be a butterfly violation)",
            transform=ax.transAxes, fontsize=8)

    for model, colour, marker in (("ssvi_surface", SURFACE_C, "o"),
                                  ("ssvi_slice", SLICE_C, "s"),
                                  ("svi_slice", SVI_C, "^")):
        d = per[per["model"] == model].sort_values("T")
        bx.plot(d["T"] * DAYS, d["g_min"], marker=marker, ms=4, lw=1.3, color=colour,
                label=model)
    bx.axhline(0.0, color="crimson", lw=1.2)
    bx.set_xscale("log")
    bx.set_xlabel("days to expiry")
    bx.set_ylabel(r"$\min_k g(k)$")
    bx.set_title("Worst butterfly value of each fit")
    bx.legend()
    bx.text(0.02, 0.06, f"calendar: min $\\Delta w$ = {rep['calendar_min_dw']:.2e}\n"
                        f"violating pairs = {int(not rep['calendar_free'])}",
            transform=bx.transAxes, fontsize=8)
    return _save(fig, "fig03_arbitrage.png")


def fig_density() -> Path:
    """Risk-neutral densities against the flat-volatility lognormal benchmark."""
    curves = pd.read_parquet(RESULTS / "density_curves.parquet")
    diag = pd.read_csv(RESULTS / "density_diagnostics.csv")
    curves = curves[curves["base"] == "BTC"]
    diag = diag[diag["base"] == "BTC"]
    Ts = np.sort(curves["T"].unique())
    Ts = Ts[Ts >= 5.0 / DAYS]
    pick = [Ts[i] for i in np.unique(np.linspace(0, len(Ts) - 1, 4).round().astype(int))]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for ax, t in zip(axes.ravel(), pick):
        for model, colour, ls in (("ssvi_surface", SURFACE_C, "-"), ("svi_slice", SVI_C, "--")):
            d = curves[(curves["model"] == model) & (np.isclose(curves["T"], t))].sort_values("K")
            ax.plot(d["K"], d["q"], color=colour, ls=ls, lw=1.5, label=model)
            if model == "ssvi_surface":
                ax.plot(d["K"], d["q_flat"], color=FLAT_C, ls=":", lw=1.4,
                        label="flat-vol lognormal")
        row = diag[(diag["model"] == "svi_slice") & (np.isclose(diag["T"], t))].iloc[0]
        F = float(row["F"])
        ax.set_xlim(0.55 * F, 1.9 * F)
        ax.set_title(f"{t * DAYS:.0f} days, flat benchmark vol {row['atm_iv'] * VOL:.1f}%")
        ax.set_xlabel("strike $K$")
        ax.set_ylabel("risk-neutral density $q(K)$")
        ax.text(0.02, 0.95, f"SVI slice: $P(K<0.8F)$ {row['rnd_below_0.8x']:.3f} "
                            f"(flat {row['flat_below_0.8x']:.3f})\n"
                            f"$P(K>1.25F)$ {row['rnd_above_1.25x']:.3f} "
                            f"(flat {row['flat_above_1.25x']:.3f})",
                transform=ax.transAxes, va="top", fontsize=8)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("BTC: density implied by the fitted smile, and the lognormal benchmark "
                 "at the same ATM volatility", fontsize=10, fontweight="bold")
    return _save(fig, "fig04_density.png")


def fig_signal() -> Path:
    """Reversion of the cross-fitted deviation, its noise floor and its cost."""
    dec = pd.read_csv(RESULTS / "signal_deciles.csv")
    noise = pd.read_csv(RESULTS / "noise_floor.csv")
    summary = json.loads((RESULTS / "signal_summary.json").read_text())
    cost = float(summary["frame"]["cost_round_trip_vol_pts"])
    floor = float(summary["frame"]["min_vega_usd"])

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    base = dec[dec["horizon"] == 1].sort_values("bin")
    ax.plot(base["bin"], base["mean_r0_vol_pts"], "k--", lw=1.4, label="day 0")
    for h, colour in zip(sorted(dec["horizon"].unique()),
                         plt.get_cmap("plasma")(np.linspace(0.1, 0.8, dec["horizon"].nunique()))):
        d = dec[dec["horizon"] == h].sort_values("bin")
        ax.plot(d["bin"], d["mean_r1_vol_pts"], marker="o", ms=3.5, lw=1.3, color=colour,
                label=f"day {h}")
    ax.set_xlabel("decile of day-0 deviation (vol pts)")
    ax.set_ylabel("mean deviation (vol pts)")
    ax.set_title("Deviation reverts towards zero")
    ax.legend(ncol=2)

    ax = axes[1]
    d = noise[(noise["panel"] == "snapshot") & (noise["by"] == "vega_bucket")].sort_values(
        "median_vega_usd")
    ax.plot(d["median_vega_usd"], d["sd_meas_vol_pts"], marker="o", ms=4, color=SURFACE_C,
            label="sd of a row's deviation")
    ax.plot(d["median_vega_usd"], d["sd_meas_robust_vol_pts"], marker="s", ms=4,
            color=SLICE_C, label="same, MAD-robust")
    ax.axvline(floor, color="crimson", lw=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("median vega of the bucket (USD per vol point)")
    ax.set_ylabel("measurement sd (vol pts)")
    ax.set_title(f"Noise floor; the screen is vega $\\geq$ {floor:.0f}")
    ax.legend()

    ax = axes[2]
    h1 = dec[dec["horizon"] == 1].sort_values("bin")
    capture = [h1.iloc[0]["mean_r0_vol_pts"] - h1.iloc[0]["mean_r1_vol_pts"],
               h1.iloc[-1]["mean_r0_vol_pts"] - h1.iloc[-1]["mean_r1_vol_pts"]]
    ax.bar(["cheapest decile", "richest decile"], np.abs(capture), color=[SURFACE_C, SLICE_C],
           width=0.55, label="one-day reversion")
    ax.axhline(cost, color="crimson", lw=1.4, label=f"taker round trip {cost:.2f} vol pts")
    ax.set_ylabel("vol points")
    ax.set_title("Reversion against the cost of crossing")
    ax.legend()
    return _save(fig, "fig05_signal.png")


def fig_multiple_testing() -> Path:
    """The 60-variant grid against four corrections and the joint bootstrap."""
    grid = pd.read_csv(RESULTS / "signal_grid.csv")
    summary = json.loads((RESULTS / "signal_summary.json").read_text())
    joint = summary["joint"]
    m = len(grid)
    alpha = 0.05

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    p = np.sort(grid["p_nw"].to_numpy(float))
    rank = np.arange(1, m + 1)
    ax.plot(rank, p, marker="o", ms=3.5, lw=1.2, color=SURFACE_C, label="sorted $p$ (Newey-West)")
    ax.plot(rank, alpha * rank / m, color=SLICE_C, lw=1.3, label="Benjamini-Hochberg")
    ax.plot(rank, alpha * rank / (m * np.sum(1.0 / rank)), color=SVI_C, lw=1.3,
            label="Benjamini-Yekutieli")
    ax.plot(rank, alpha / (m - rank + 1), color="#6a3d9a", lw=1.3, ls="--", label="Holm")
    ax.axhline(alpha / m, color="crimson", lw=1.3, ls=":", label="Bonferroni")
    ax.set_yscale("log")
    ax.set_xlabel("variant rank")
    ax.set_ylabel("p-value")
    ax.set_title(f"{m} variants, {joint['n_days']} days")
    ax.legend(loc="lower right")

    grid = grid.copy()
    grid["row"] = (grid["benchmark"] + " | " + grid["measure"] + " | n>=" +
                   grid["min_trades"].astype(str))
    piv_t = grid.pivot_table(index="row", columns="horizon", values="t_nw")
    piv_p = grid.pivot_table(index="row", columns="horizon", values="p_by")
    im = bx.imshow(piv_t.to_numpy(float), cmap="RdBu_r", aspect="auto",
                   vmin=-np.nanmax(np.abs(piv_t.to_numpy(float))),
                   vmax=np.nanmax(np.abs(piv_t.to_numpy(float))))
    bx.set_xticks(range(piv_t.shape[1]), [str(c) for c in piv_t.columns])
    bx.set_yticks(range(piv_t.shape[0]), piv_t.index)
    bx.set_xlabel("horizon (days)")
    bx.set_title("t-statistic of persistence; $\\star$ survives BY at 5%")
    for i in range(piv_t.shape[0]):
        for j in range(piv_t.shape[1]):
            val = piv_t.to_numpy(float)[i, j]
            star = "*" if piv_p.to_numpy(float)[i, j] < alpha else ""
            bx.text(j, i, f"{val:.1f}{star}", ha="center", va="center", fontsize=7,
                    color="white" if abs(val) > 0.6 * np.nanmax(np.abs(piv_t.to_numpy(float)))
                    else "black")
    fig.colorbar(im, ax=bx, shrink=0.85, label="$t$ (Newey-West)")
    ax.text(0.02, 0.97, f"joint max-$t$ bootstrap: observed {joint['max_t_obs']:.2f}, "
                        f"95% null {joint['threshold_95']:.2f}, p = {joint['p_max']:.4f}",
            transform=ax.transAxes, fontsize=8, va="top",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    return _save(fig, "fig06_multiple_testing.png")


FIGURES_FUNCS = {"surface": fig_surface, "smiles": fig_smiles, "arbitrage": fig_arbitrage,
                 "density": fig_density, "signal": fig_signal,
                 "multiple_testing": fig_multiple_testing}


def main(only: list[str] | None = None) -> None:
    plt.rcParams.update(STYLE)
    for name, fn in FIGURES_FUNCS.items():
        if only and name not in only:
            continue
        print(f"[{name}] {fn()}", flush=True)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in FIGURES_FUNCS] or None)
