# Vol Surface Lab

[![CI](https://github.com/Virus-Preet/vol-surface-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Virus-Preet/vol-surface-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![137 tests](https://img.shields.io/badge/tests-137%20passing-brightgreen)](#validation-anchors)

Arbitrage-free implied volatility surfaces from free public option data: SSVI
calibration, risk-neutral density extraction, and a formally tested
relative-value signal.

One pinned dataset answers three questions:

1. **Can a surface that is arbitrage-free by construction replace a
   five-parameter-per-slice fit?** 14 parameters for the whole surface instead
   of 55, at a cost of 3.4254 vol points of RMSE on BTC.
2. **Does the fitted surface reprice to a genuine risk-neutral density?** Yes —
   to a relative error of 7.58e-5, with total mass 0.99945–1.00000 and a mean
   equal to the forward.
3. **Is a traded option's deviation from that surface a tradable signal?** It
   mean-reverts with a daily coefficient of 0.4234 (t = 11.22) and survives
   every multiplicity correction tried, but the free SVI slice is *not* a usable
   benchmark out of sample.

| | |
| --- | --- |
| Surface | 14 parameters, RMSE 3.4254 vol pts (BTC), butterfly- and calendar-clean |
| Density | reprices to 7.58e-5; mass 0.99945–1.00000; mean/forward 1.0000 |
| Panel | 797,826 trades over 90 days; the exchange's own IV reproduced to a median 0.549 vol pts |
| Signal | φ = 0.4234 per day (t = 11.22), reliability 0.7968, 32 of 60 variants survive Benjamini-Yekutieli |

Every number in this file is re-derived from the artifacts in `results/` by
`tests/test_readme.py`, and the inputs behind them are re-run against
`data/frozen/` by `tests/test_frozen_inputs.py`; if either drifts, the suite fails.
That is one kind of check; whether `run_all.py` regenerates the committed files at
all is another, and it is gated by [the reproducibility receipt](#reproducing-the-artifacts).

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q          # the suite, including the README check
python3 run_all.py            # rebuild every artifact and figure (255 s, 10-core macOS)
python3 src/figures.py        # figures only, from the artifacts on disk
```

The pinned inputs in `data/frozen/` are what the analysis reads, so nothing has
to be downloaded to reproduce the results. `python3 src/fetch_data.py` re-fetches
them from the two public endpoints (raw responses are cached in `data/raw/`,
which is git-ignored).

## Data

Two free, public, no-auth endpoints, fetched 2026-12-26T09:08:04+00:00:

* **Bybit** `https://api.bybit.com/v5/market/tickers?category=option&baseCoin=BTC`
  (and `ETH`), plus `/instruments-info` — a full option-chain snapshot. Bybit
  options are USDT-settled, so the Black-76 machinery applies exactly. This is
  the surface that is calibrated and turned into a density.
* **Deribit** `https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time`
  — every historical option *trade*, with the exchange's own implied volatility,
  index price and mark price on each print. Checked 2026-12-26: the live host
  returned no trades at all for a window 55 days old, so the history host is
  what makes a 90-day transaction panel possible.

| file (`data/frozen/`) | rows | sha256 (first 12) |
| --- | --- | --- |
| `bybit_chain_20261226.parquet` | 1,396 | `6ce1e81b37a3` |
| `deribit_btc_daily.parquet` | 45,448 | `a3fb40e359d9` |
| `deribit_btc_forwards.parquet` | 1,158 | `58d41659bc29` |
| `deribit_btc_snapshot.parquet` | 24,946 | `4f7c34f3f4dd` |

Full digests are in `data/frozen/manifest.json`. The Deribit window is
2026-09-27 to 2026-12-25: 90 days, 797,826 trades, 4,987 instruments.

## Method

### Surface

Total implied variance for log-moneyness `k = ln(K/F)` and expiry `T`:

```
w(k, T) = theta(T)/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))
phi(theta) = eta / theta**gamma
```

Three global parameters (`rho`, `eta`, `gamma`) plus one `theta` per expiry.
`theta` is reparameterised as `theta_1 + cumsum(deltas)` with `deltas >= 0`, so
the term structure of total variance is monotone by construction; the fit is
unweighted least squares on implied volatility from several starts. Whether the
result really is free of butterfly and calendar arbitrage is then *measured*
rather than assumed: Durrleman's `g(k)` is evaluated on a 601-point grid over
`k in [-3, 3]` for every expiry, and the calendar condition is checked as the
smallest `w(k, T2) - w(k, T1)` across expiries.

The ladder has three rungs: the surface above (14 parameters for 11 expiries),
one SSVI slice per expiry (33 parameters — `theta`, `rho`, `eta` free per slice,
`gamma` fixed), and a free five-parameter SVI slice per expiry (55 parameters).

### Density

The risk-neutral density is the second derivative of the call price in the
strike, written in terms of `w(k)`:

```
p(k) = g(k) / sqrt(2*pi*w) * exp(-d^2 / 2),   d = -k / sqrt(w) - sqrt(w) / 2
q(K) = p(k) / K
```

`g` is Durrleman's function, so `g >= 0` is exactly the condition that the
density is non-negative. The construction is only trustworthy if the
normalisation is right, so it is repriced: integrating the payoff against `q`
over a 24,001-point grid must return the Black-76 price of the same surface.

### Trade panel

Deribit contracts are coin-margined: the premium is quoted in BTC and the
payoff in USD is `premium * index`, which is a vanilla option. The panel inverts
each print with Black-76 (discount factor 1) on **the expiry's implied forward,
not the index** — the forward/index ratio runs from 1.0002 at 0–7 days to 1.0310
beyond 180 days, so pricing at the index is a systematic error, not a
rounding detail.

Two independent routes to that forward are compared on every (day, expiry)
group: the forward implied by the exchange's own IVs, and the model-free
put-call parity forward from time-matched call/put pairs.

Because a 24-hour average mixes moments with different volatility levels, the
signal panel keeps only the trades within ±2 hours of the day's volume-weighted
trade time, so every row of a day is measured over the same window. The cost is
that 74.8 % of the day's trades are dropped; the benefit is in the table below.

A pre-registered vega floor of **USD 10 per vol point** is applied before any
persistence number is computed. It is the level at which the split-half
measurement noise falls below one vol point, and the sensitivity of the headline
result to that choice is reported rather than assumed.

### Signal

For each (day, instrument) the deviation `r` is the cross-fitted gap between the
traded implied volatility and the benchmark surface. Cross-fitting is 5-fold
with folds seeded per date, so a quote never informs its own benchmark; groups
too thin to fit (fewer than 8 training quotes) are not scored and the share
scored is reported.

* **Reliability** — the same benchmark is fitted to the even and to the odd
  trades of each row; the Spearman-Brown correction of their correlation is the
  share of the deviation's variance that is signal rather than measurement
  noise.
* **Persistence** — the daily slope of `r1` on `r0` (Fama-MacBeth), with a
  Newey-West t-statistic (lag 5), a pooled regression with day-clustered
  standard errors, and the daily Pearson and Spearman correlations as
  distribution-free checks.
* **Tradability** — the deviation's true standard deviation
  (`sd_obs * sqrt(reliability)`) against the measured taker round trip, the mean
  gap between the traded IV and the exchange's mark for taker buys minus the
  same for taker sells.
* **Multiple testing** — the whole design is re-run as a 60-variant grid
  (3 benchmarks x 2 volatility measures x 2 trade-count floors x 5 horizons),
  corrected with Benjamini-Hochberg, Benjamini-Yekutieli, Holm and Bonferroni,
  and judged jointly with a max-t bootstrap that resamples whole days in blocks
  of three (2,000 draws), so the variants' cross-sectional correlation survives.

The reliability correction divides the observed slope by the reliability, which
is the textbook correction for white measurement error in both legs of the
regression. It assumes the true deviation is AR(1) and that one day's noise is
independent of the next; the observed slope is the conservative headline and the
corrected value is reported beside it.

## Results

### Surface

![SSVI surface](figures/fig01_surface.png)

| base | model | parameters | quotes | RMSE (vol pts) | min `g` | min calendar `Δw` |
| --- | --- | --- | --- | --- | --- | --- |
| BTC | ssvi_surface | 14 | 334 | 3.4254 | 0.2527 | 6.95e-4 |
| BTC | ssvi_slice | 33 | 334 | 0.8793 | 0.2540 | 7.36e-4 |
| BTC | svi_slice | 55 | 334 | 0.1423 | 0.1876 | 7.51e-4 |
| ETH | ssvi_surface | 14 | 235 | 2.8780 | 0.2516 | 6.25e-4 |
| ETH | ssvi_slice | 33 | 235 | 1.6350 | 0.2534 | 6.39e-4 |
| ETH | svi_slice | 55 | 235 | 0.2958 | 0.1678 | 6.55e-4 |

All six fits are butterfly-free (`g > 0` everywhere on the grid) and
calendar-free. Going from 55 parameters to 14 costs 3.28 vol points of RMSE on
BTC. That gap is the price of one `(rho, eta, gamma)` for all eleven expiries,
not of arbitrage-freeness — the unconstrained slices measure clean too — and
the next section shows what the single surface buys.

![Smiles](figures/fig02_smiles.png)

![Arbitrage](figures/fig03_arbitrage.png)

### Density

Repricing the density back to the quotes is the check that the whole
construction is right: the largest relative error is 7.58e-5 (BTC 7.05e-5, ETH
7.58e-5), total mass is 0.99945–1.00000 for BTC and 0.99992–1.00000 for ETH, the
mean equals the forward to 1.0000, and the density is positive everywhere on the
quoted range.

Tail probabilities implied by the BTC SSVI surface, against a flat-volatility
lognormal at the same ATM volatility:

| days | P(K < 0.8F) | flat | ratio | P(K > 1.25F) | flat | ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 1.02† | 6.05e-4% | 1.61e-27% | 3.76e+23× | 1.81e-6% | 1.28e-27% | 1.41e+21× |
| 2.02† | 0.0438% | 3.53e-9% | 1.24e+7× | 0.0015% | 2.81e-9% | 5.18e+5× |
| 3.02† | 0.2337% | 7.96e-5% | 2,936× | 0.0195% | 6.31e-5% | 309× |
| 6.02 | 1.6013% | 0.1579% | 10.14× | 0.3740% | 0.1237% | 3.02× |
| 13.02 | 4.7652% | 2.3606% | 2.02× | 1.9294% | 1.8136% | 1.06× |
| 20.02 | 7.6372% | 5.6533% | 1.35× | 3.8429% | 4.2744% | 0.90× |
| 34.02 | 12.2357% | 11.6395% | 1.05× | 7.4251% | 8.5724% | 0.87× |
| 62.02 | 18.6951% | 19.9863% | 0.94× | 12.7723% | 14.1185% | 0.90× |
| 90.02 | 22.6942% | 24.8695% | 0.91× | 15.9379% | 17.0456% | 0.94× |
| 181.02 | 32.4384% | 35.8565% | 0.90× | 22.2993% | 22.3596% | 1.00× |
| 272.02 | 38.3481% | 42.0380% | 0.91× | 24.8576% | 24.2664% | 1.02× |

† the 0.8F and 1.25F thresholds lie outside the quoted strike range at these
tenors, so those rows are the fitted wings extrapolated, not market quotes.

The left tail is dramatically heavier than the flat benchmark at the short end
and *thinner* beyond about two months — the smile is a short-dated phenomenon,
and a single "the tails are fatter" claim would be wrong at 62 days.

![Density](figures/fig04_density.png)

The surface's density inherits the surface's wing misfit: at the most extreme
quoted strike the model is up to 14.43 vol points (BTC) and 16.80 (ETH) away
from the market. The SVI-slice density, which fits each expiry on its own, has a
wing gap of at most 0.774 (BTC) and 1.649 (ETH). The two are the same
trade-off as the ladder above, seen in density space.

### Panel

| check | full day | ±2 h window |
| --- | --- | --- |
| call/put gap at the same strike, median | 1.892 vol pts | 1.182 vol pts |
| forward routes, correlation | 0.489 | 0.871 |
| forward routes, median difference | −2.35 bps | +0.10 bps |
| taker round trip | 1.994 vol pts | 1.384 vol pts |

The residual call/put gap is not a forward error — it is intraday volatility
drift. Within a (day, expiry) group, the median standard deviation of the
4-hour bucket levels is 1.250 vol points over 823 groups (1.916 at 0–7 days),
which is the same size as the gap the window removes.

The two forward routes agree on 307 groups with a correlation of 0.930 and a
median difference of +3.2 bps, growing with maturity (−0.90 bps at 0–7 days to
+34.9 bps beyond 180 days) — the same contango the index-priced inversion shows.

### Signal

The screened frame is 17,645 rows over 90 days and 977 (day, expiry) groups.

| benchmark | out-of-fold RMSE | in-sample RMSE | reliability | φ | t (Newey-West) |
| --- | --- | --- | --- | --- | --- |
| ssvi_surface | 2.048 | 1.860 | 0.7968 | 0.4234 | 11.22 |
| ssvi_slice | 2.021 | 1.593 | 0.6682 | 0.3858 | 9.88 |
| svi_slice | 6.443 | 1.296 | 0.4316 | −0.0078 | −0.05 |

The headline variant (SSVI surface, own IV, at least one trade, one-day horizon)
is built from 9,319 pairs over 89 days: φ = 0.4234 (t = 11.22, p = 1.2e-18),
pooled slope 0.3135 (t = 5.97), mean rank correlation 0.3788 (t = 13.68), and a
reliability-corrected slope of 0.5313. The deviation's true standard deviation
is 1.828 vol points against a measured taker round trip of 0.4033 — a ratio of
4.53 (2.71 on the MAD-robust version).

The extreme deciles revert by 1.999 vol points (cheapest decile, −2.766 to
−0.767) and 1.846 vol points (richest decile, 2.954 to 1.108) in one day.

![Signal](figures/fig05_signal.png)

**The free SVI slice is a negative result.** It has the best in-sample fit
(1.296 vol points) and the worst out-of-fold fit (6.443, driven by a handful of
wild fits — the median absolute error is 0.524 and the 99th percentile 8.589),
and its persistence is indistinguishable from zero. Its deviations are mostly
fit instability, so the φ ≈ 0 it produces is not evidence against mean
reversion — it is evidence that a five-parameter slice per day is too fragile to
be a benchmark.

**Sensitivity to the vega floor** (the screen is the only discretionary choice in
the frame):

| panel | vega floor | rows | reliability | φ | t | φ corrected | round trip | sd/cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| snapshot | 0 | 21,862 | 0.4804 | 0.5801 | 14.71 | 1.2077 | 0.7645 | 4.81 |
| snapshot | 3 | 20,460 | 0.7630 | 0.5154 | 11.88 | 0.6755 | 0.4643 | 7.14 |
| snapshot | 10 | 17,645 | 0.7968 | 0.4234 | 11.22 | 0.5313 | 0.4033 | 4.53 |
| snapshot | 30 | 11,517 | 0.8278 | 0.2876 | 6.76 | 0.3474 | 0.2508 | 4.77 |
| daily | 10 | 31,085 | 0.8046 | 0.4124 | 12.44 | 0.5126 | 0.3066 | 13.33 |

Every row is priced on its own frame: the last column divides that row's
noise-corrected standard deviation by that row's measured round trip, so the
ratios do not share a denominator.

The observed slope *falls* as the screen tightens, which is the opposite of what
pure measurement noise predicts (attenuation would make the noisy row's slope
smaller, not larger). The correction makes the point sharper: at the unscreened
floor the corrected slope is 1.2077, impossible for a stationary AR(1), so the
noise in the cheap rows is not white — it is a persistent artefact (a print
pinned to a tick, a stale mark), and that is exactly why the floor is applied.

**Multiple testing.** Of the 60 variants, 35 have a Newey-West p below 0.05;
34 survive Benjamini-Hochberg, 32 Benjamini-Yekutieli, and 28 survive both Holm
and Bonferroni. The joint test is stronger than any of them: the largest *plain*
t-statistic in the grid — the bootstrap's own statistic, column `t_boot` of
`results/signal_grid.csv` — is 15.53 against a 95 % threshold of 4.42 from the
max-t null, with p = 0.0005, the resolution floor of 2,000 resamples. The
largest Newey-West t is 11.22; the joint test uses the plain one because the
block resampling already carries the autocorrelation into the null.

![Multiple testing](figures/fig06_multiple_testing.png)

## Validation anchors

The lab is checked against numbers it did not produce:

* **The exchange's own implied volatility.** Inverting all 793,505 invertible
  prints (99.46 % of 797,826) with the lab's Black-76 at the index reproduces
  the exchange's printed IV to a median 0.549 vol points (95th percentile
  3.324). The residual grows with maturity — 0.287 vol points below 7 days,
  2.648 beyond 180 days — which is the forward basis, not a model error.
* **The exchange's mark.** On the Bybit snapshot the lab's IV matches the
  exchange's mark IV to a median 0.015 vol points (maximum 0.035), the call/put
  parity gap is 2.0e-12 vol points, the discount factor is 1 to 5e-8, and the
  forward matches the underlying to 4.1e-6 relative.
* **The panel against the tape.** The panel's IV against the exchange's IV on
  the same rows: median 0.083 vol points over 22,652 rows.
* **Two independent forward routes.** Correlation 0.930 over 307 groups.
* **The density against the surface it came from.** Repricing error 7.58e-5.

## Reproducing the artefacts

`run_all.py` *overwrites* `results/` and `figures/`, so a green `pytest` after it
proves the regenerated files are self-consistent — it never sees what was
committed. `src/repro.py` closes that gap, and the weekly `reproduce` job runs it
against a snapshot taken before the rebuild:

```bash
mkdir baseline && cp -R results figures baseline/
python3 run_all.py
python3 -m src.repro --baseline baseline --out repro-receipt.json   # exit 1 on drift
```

Every artifact is graded `identical`, `within-tolerance` or `drift`. A number may
move by one step in its own last written digit: two floats that round to adjacent
values are one bit of reduction order apart, which is what BLAS and libm do between
platforms. A number written without a fractional digit gets no such allowance —
`n_obs` coming back as 335 instead of 334 is a result change, not noise — and so do
counts, dates, labels, column names and row order. The parquet density grid holds
full doubles, where "the last written digit" is not a thing, so it is graded on
schema and row count exactly and on a 1e-12 relative move per float column instead.
Figures are graded on pixel geometry rather than bytes, because PNG output depends on
the renderer build; their SHA-256s are recorded either way. The receipt also carries
the environment under test and the digest of every frozen input the rebuild consumed,
so a claim about this repo can be tied to a specific run.

`tests/test_repro.py` (44 cases) tampers with copies of this repo's own artifacts,
one field at a time — an `n_quotes_chain` off by one, two `surface_fit.csv` rows
exchanged, a renamed parquet column, a figure with a new pixel size, a dropped file,
an invented file — so a gate that silently passed everything could not survive its
own test suite.

[`repro-receipt.json`](repro-receipt.json) is the last verified result: a full
`run_all.py` rebuild of a clean export of `bc9e64e`, graded against the artifacts
that export committed.

> **identical** — 24 artifacts, 0 within-tolerance, 0 drift: all 1,709 fields of
> `results/summary.json`, all 66 cells of `results/surface_fit.csv`, the
> 161,260-row density grid, and all six figures byte-for-byte. Python 3.13.15,
> numpy 2.5.4, pandas 3.1.1 on macOS/arm64, `pipeline_seconds` **255 s**.

The weekly `reproduce` job runs the same gate on a Linux runner (Mondays 06:30 UTC)
and publishes its own receipt as a build artifact, with the verdict table in the run
summary — cross-platform equality is the claim still owed, since the two runs share
nothing but the committed artifacts.

## Limitations

* **The panel is one asset in one regime.** 90 days of BTC only; the ETH chain
  is used for the surface and the density, not for the signal. Nothing here
  shows the signal survives a different volatility regime or a different
  underlying.
* **No execution model.** The cost is a measured taker bounce, not a fill
  model, and there is no P&L backtest, no position sizing and no inventory
  constraint. A 4.53 ratio of signal to cost is not a Sharpe ratio.
* **The exchange's marks are themselves a model.** "Arbitrage-free" here means
  the fitted surface has a non-negative density and a monotone term structure on
  the checked grid; it does not mean the quoted market is arbitrage-free.
* **The density is only as good as the wings.** The surface density inherits up
  to 14.43 vol points of wing misfit at the extreme quoted strike (Section
  "Density"); the tail probabilities beyond the quoted range are extrapolation.
* **The reliability correction is a model.** It assumes an AR(1) truth and white
  noise, and the sensitivity table shows that assumption failing at low vega.
* **The two volatility measures are not independent.** The grid varies the
  benchmark, the measure, the trade-count floor and the horizon — 60 variants
  from four knobs, not 60 independent ideas, which is why the joint bootstrap
  matters more than the per-variant corrections.
* **No paper citations.** The SSVI and SVI parameterisations are implemented
  from their standard definitions and verified numerically (derivatives against
  finite differences, `g >= 0`, calendar monotonicity, density repricing); the
  no-arbitrage conditions are checked on a grid rather than cited from a
  closed-form constant.

## Repository layout

```
run_all.py              every section, then every figure
requirements.txt        pinned dependencies
src/black.py            Black-76, vega, forward and IV inversion
src/symbols.py          Bybit and Deribit symbol parsing
src/fetch_data.py       the two public endpoints -> data/frozen
src/snapshot.py         Bybit chain -> calibration quotes
src/ssvi.py             SSVI surface, slices, Durrleman g, arbitrage report
src/svi.py              free SVI slice, calendar check
src/density.py          risk-neutral density, repricing, moments
src/validation.py       trade IV check, drift, forward routes, taker bounce
src/signal.py           cross-fitting, split-half, persistence, grid, bootstrap
src/stats.py            Newey-West, BH/BY/Holm/Bonferroni, max-t bootstrap
src/analysis.py         the four sections and every artifact
src/figures.py          the six figures, from artifacts only
src/repro.py            committed-vs-regenerated receipt
tests/                  unit tests, the README check, the frozen-input check,
                        and the tamper tests for src/repro.py
data/frozen/            the pinned inputs and their manifest
results/                every artifact quoted above
figures/                fig01..fig06
```

## Licence

MIT — see `LICENSE`.
