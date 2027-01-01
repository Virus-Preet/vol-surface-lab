# Contributing

This repository calibrates an arbitrage-clean volatility surface, turns it into a
risk-neutral density, and measures a signal against a *measured* transaction cost.
The artefacts in `results/` are the product, and `tests/test_readme.py` re-derives
every number the README quotes straight out of them. So the bar for a change is not
"does it run", it is "does the README still say only what the artefacts support".

## Set up

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q          # the whole suite, README check included
```

That last command is green on a fresh clone with nothing downloaded: the pinned
inputs in `data/frozen/` are what the analysis reads, and they ship in the repo.
Continuous integration installs the same `requirements.txt` and runs on the Python
version named in `.github/workflows/ci.yml`.

`python3 run_all.py` rebuilds every artefact and figure. It is long and it is
network-bound at the fetch step, which is why the `reproduce` job in CI runs only on
schedule or dispatch and never on a push. Keep it that way: the `tests` job has to
stay fast and offline.

## The suite checks the README on purpose

`tests/test_readme.py` rebuilds each published figure from `results/` and asserts the
resulting string appears in `README.md`; it also pins the test-count badge against
what pytest actually collects. So:

- If you change an artefact, that file fails. The fix is to update the README
  sentence in the same commit, not to loosen the assertion.
- If you add a test, the badge count moves too, and the same test tells you so.
- A number that cannot be derived from a committed artefact does not belong in the
  README. Say where it came from instead.

`data/frozen/` is content-addressed: `data/frozen/manifest.json` carries the digests
and `tests/test_frozen_inputs.py` pins the row counts, the exact columns and the
published quantities that depend on them. Replacing or adding a frozen input means
updating both, and it changes what the committed results mean. The re-fetchable raw
responses live in `data/raw/`, which is git-ignored.

## Two traps worth knowing before you start debugging

- **`results/density_curves.parquet` is not the density the README integrates.** It
  keeps only strikes in `(0.4F, 2.5F)`, so summing it gives a mass below the
  published range. The published mass comes from `results/density_diagnostics.csv` on
  the full grid. The docstring in `tests/test_frozen_inputs.py` records this.
- **Some residuals are libm noise, not measurements.** The Bybit chain is internally
  consistent, so its call/put parity gap is zero in theory and lands at whatever the
  root finder's last iteration leaves behind — the leading digit differs between
  macOS and glibc. The `same()` helper in `tests/test_frozen_inputs.py` pins those by
  size for that reason. Do not "tighten" one back to a relative tolerance; it will
  redden Linux and tell you nothing.

## Rules that decide whether a pull request lands

1. **Never hand-edit `results/` or `figures/`.** Change `src/` and regenerate with
   `python3 run_all.py`, so the diff is pipeline output.
2. **A surface change has to stay arbitrage-clean.** Better RMSE at the cost of a
   negative `g` or a broken calendar ordering is a regression, not an improvement;
   the arbitrage report in `src/ssvi.py` and the density tests are what say so.
3. **A new grid variant joins the family, it does not stand alone.** The grid is many
   variants of a handful of knobs — benchmark, measure, trade-count floor, horizon —
   and the README reports corrections and a joint bootstrap over the whole family for
   exactly that reason. Any new variant has to be corrected with the others, not
   quoted as a standalone p-value.
4. **No new runtime dependency without an issue first.** `requirements.txt` is `==`
   pinned to the versions that produced the committed results.
5. **Conventional Commits** (`fix:`, `test:`, `docs:`, `perf:`, `ci:`, `chore:`), one
   logical change per commit, the *why* in the body.

## Formatting

`.editorconfig` carries the rules the committed tree already follows: LF endings, no
tabs, a final newline, four spaces in Python, two in YAML, JSON and Markdown. It is
applied by the editor, not by CI, so check your diff for whitespace noise before
requesting review. README prose is wrapped by hand — leave lines you did not need to
touch alone so the diff stays reviewable.

## Asking for help

Open an issue. The most useful report pastes the exact command, the raw output, and
`git rev-parse HEAD`, unsummarised.
