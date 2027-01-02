# Changelog

Notable changes to this repository. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); `v1.0.0` is the first
tag, so there is no earlier release to compare against.

Every SHA below is a commit on `main`. Numbers carry the artefact they were read
from, and the suite checks them: `tests/test_readme.py` pins the README's quoted
numbers to `results/`, and `tests/test_frozen_inputs.py` pins `results/` to the
digests in `data/frozen/manifest.json`.

## [Unreleased]

Work on `main` after `v1.0.0` (published 2026-12-30, tagging `6670494`).

### Added

- Contributing guide, bug/change issue forms, a pull-request template and an
  `.editorconfig` derived from auditing every tracked text file (`2f83436`).
- `src/repro.py`: compares a regenerated tree against the committed artefacts and
  writes `repro-receipt.json`, carrying the verdict, the environment, the digest of
  every frozen input and the pipeline wall clock. Until now the `reproduce` job
  rebuilt `results/` and `figures/` and then tested the rebuilt files against
  themselves, so no code in this repo could answer the question the job exists to ask.
- `tests/test_repro.py`: 44 cases that tamper with copies of this repo's own artefacts,
  one field at a time — an `n_quotes_chain` off by one, two `surface_fit.csv` rows
  exchanged, a renamed parquet column, a figure with a new pixel size, a dropped file,
  an invented file — plus the committed tree graded against itself at 24 identical
  artefacts. The gate is what is under test.
- The `reproduce` job snapshots the committed artefacts before the rebuild, gates the
  run on the receipt, and prints the verdict table in the run summary (`c18239c`,
  `d595b26`). Receipt kept in the tree from the rebuild that produced it:
  `run_all.py` against a clean export of `bc9e64e` in a separate directory on
  macOS/arm64, Python 3.13.15, numpy 2.5.4, pandas 3.1.1 — **24 artefacts identical,
  0 drift**, 1,709 JSON fields, the 161,260-row density grid and all six figures
  byte-for-byte, `pipeline_seconds` 255 s. The cross-platform claim is still owed to
  the scheduled runner.
- `ruff.toml` and a `ruff check` step in the CI `tests` job, with ruff pinned to
  0.17.5 because the rule set shifts between releases (`2db3336`). The rule set is
  E4/E7/E9/F plus isort; `line-length` is 120 purely as isort's wrap width, and
  E501 stays off, matching `.editorconfig`.

### Changed

- Quick start says the rebuild takes 255 s (measured here, 10-core macOS/arm64, frozen
  inputs already on disk) instead of the earlier "~30 min on 10 cores", and the
  workflow comment records that the runner has no measured number yet. Nothing about
  the job changed: `timeout-minutes: 240` stays until a scheduled run says otherwise.
- Import blocks sorted and rewrapped by `ruff check --fix`, with no hand edits;
  `svi_g` (`src/figures.py`) and `fit_ssvi_slice` (`tests/test_surface.py`) were
  imported and never used (`9793bbc`).

### Removed

- `headline_resid` in `signal_benchmarks`: initialised to `None`, assigned the
  headline benchmark's residual panel, never read (`9127396`). Whether that panel
  should be published at all is tracked as #9, so the binding went and the question
  stayed open. The two `w = lambda x: ...` bindings in the derivative tests became
  named functions in the same commit.

## [1.0.0] - 2026-12-30

First tagged release: SSVI volatility surfaces, risk-neutral density and a
cross-fitted relative-value signal from two free public endpoints. Tag `603b74b` on
commit `6670494`, published as GitHub release `v1.0.0`. A fresh clone reproduces
every number without a download because the pinned inputs are committed.

### Added

- `data/frozen/`: five committed inputs (four parquet plus `manifest.json` with row
  counts and SHA-256 digests), fetched 2026-12-26T09:08:04+00:00, covering Deribit
  BTC/ETH daily surfaces, a Deribit snapshot, Deribit forwards and a Bybit chain.
- `src/ssvi.py` + `src/svi.py`: surface fitting with the arbitrage checks. The
  ladder in `results/summary.json#surface.ladder` for BTC, over 11 expiries and 334
  quotes: `ssvi_surface` 14 parameters at 3.4254 vol-point RMSE, `ssvi_slice` 33 at
  0.8793, `svi_slice` 55 at 0.1423 — all three butterfly-free and calendar-free.
- `src/density.py`: risk-neutral density diagnostics (`results/density_summary.json`).
- `src/signal.py` + `src/analysis.py`: cross-fitted residual signal over a 90-day
  trade window (20260927–20261225, 797,826 trades across 4,987 instruments,
  `results/signal_summary.json#window`), with split-half reliability, persistence,
  tradability, a variant grid under multiple-testing correction, and
  `results/signal_benchmarks.csv` / `signal_persistence.csv` / `signal_deciles.csv` /
  `signal_grid.csv` / `signal_sensitivity.csv`. Headline benchmark
  `ssvi_surface` on implied volatility, horizon 1 (`results/signal_summary.json#headline`).
- `src/validation.py`: Deribit/Bybit consistency checks behind
  `results/snapshot_validation.json` and `results/trade_panel_summary.json`.
- Ten test modules under `tests/`, including `tests/test_readme.py` (every README
  number rebuilt from `results/`) and `tests/test_frozen_inputs.py` (artefacts
  pinned to the frozen inputs), and GitHub Actions with `pytest` on push/PR plus a
  scheduled full rebuild (`6670494`, `.github/workflows/ci.yml`).
