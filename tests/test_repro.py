"""The reproducibility gate, turned against deliberate edits.

A gate that never fails is indistinguishable from a gate that is not wired up, so
every status `src/repro.py` can emit is forced here on a copy of this repo's real
artefacts. The cases that would silently pass a weaker comparator are the point: an
`n_obs` off by one, a quote row in the parquet grid whose value moved beyond the
last written digit, a `surface_fit.csv` row put back in a different order, and a
figure that comes home at another pixel size.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import repro

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = "results/summary.json"
FIT = "results/surface_fit.csv"
GRID = "results/density_curves.parquet"
FIG_GEOM = "figures/fig01_surface.png"      # 2163x983 as committed
FIG_TINY = "figures/fig06_multiple_testing.png"


def tree(tmp_path: Path) -> tuple[Path, Path]:
    """A committed snapshot (baseline) and a rebuilt tree (work) that start equal."""
    baseline, work = tmp_path / "baseline", tmp_path / "work"
    for d in (baseline, work):
        (d / "results").mkdir(parents=True)
        for rel in (SUMMARY, FIT, GRID):
            shutil.copy(ROOT / rel, d / rel)
        (d / "figures").mkdir(parents=True)
        for rel in (FIG_GEOM, FIG_TINY):
            shutil.copy(ROOT / rel, d / rel)
    return baseline, work


def patch(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    text = p.read_text()
    assert old in text, f"{old!r} is not in the committed {rel} — the fixture moved"
    p.write_text(text.replace(old, new, 1))


def nudge_parquet(path: Path, column: str, factor: float) -> None:
    """Multiply one column by `factor`, leaving the file's schema and length alone."""
    table = pq.read_table(path)
    values = table.column(column).to_numpy(zero_copy_only=False).astype("float64")
    column = table.schema.field(column)
    table = table.set_column(table.schema.get_field_index(column.name), column.name,
                             pa.chunked_array([pa.array(values * factor, type=column.type)]))
    pq.write_table(table, path)


# ---- the clean case ---------------------------------------------------------

def test_an_untouched_rebuild_is_identical(tmp_path):
    baseline, work = tree(tmp_path)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "identical", receipt["artefacts"]
    assert receipt["summary"].startswith("5 artefacts")


def test_receipt_names_the_environment_and_the_inputs(tmp_path):
    baseline, work = tree(tmp_path)
    receipt = repro.build(baseline, work)
    for key in ("python", "platform", "numpy", "pandas", "commit"):
        assert key in receipt["environment"]
    # The fixture tree has no data/frozen/, so there is no manifest to report.
    assert receipt["inputs"] is None


def test_a_real_snapshot_of_this_repo_is_identical(tmp_path):
    """The fixture above is two copies of the same files; this is the actual
    question the CI job asks, answered on the committed artefacts themselves."""
    baseline = tmp_path / "baseline"
    for group in ("results", "figures"):
        shutil.copytree(ROOT / group, baseline / group)
    receipt = repro.build(baseline, ROOT)
    assert receipt["verdict"] == "identical", receipt["summary"]
    assert receipt["summary"].startswith("24 artefacts")


# ---- results/*.json ---------------------------------------------------------

@pytest.mark.parametrize("rel,old,new,expect", [
    (SUMMARY, '"n_quotes_chain": 786', '"n_quotes_chain": 785', "drift"),
    (SUMMARY, '"n_quotes_chain": 786', '"n_quotes_chain": 796', "drift"),
    (SUMMARY, '"g_min": 0.252699', '"g_min": 0.252700', "within-tolerance"),
    (SUMMARY, '"g_min": 0.252699', '"g_min": 0.252702', "drift"),
    (SUMMARY, '"median_vol_pts": 2.0067281170099704e-12',
     '"median_vol_pts": 2.0067281170099705e-12', "within-tolerance"),
    (SUMMARY, '"median_vol_pts": 2.0067281170099704e-12',
     '"median_vol_pts": 2.0067281170099900e-12', "drift"),
    (SUMMARY, '"first_day": "2026-09-27"', '"first_day": "2026-09-28"', "drift"),
    (SUMMARY, '"n_params": 14', '"n_params": 13', "drift"),
])
def test_json_leaves_graded_as_expected(tmp_path, rel, old, new, expect):
    baseline, work = tree(tmp_path)
    patch(work, rel, old, new)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == expect, receipt["artefacts"]


def test_json_drift_reports_the_field_and_both_values(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, SUMMARY, '"n_quotes_chain": 786', '"n_quotes_chain": 784')
    art = [a for a in repro.build(baseline, work)["artefacts"] if a["status"] == "drift"][0]
    worst = art["worst_fields"][0]
    assert worst["field"].endswith("n_quotes_chain")
    assert (worst["committed"], worst["rebuilt"]) == ("786", "784")
    assert worst["why"] == repro.INTEGRAL_WHY


def test_a_count_moving_by_one_is_drift_in_the_csv_too(tmp_path):
    """`parse_float=Decimal` leaves JSON integers out of the tolerance, but a CSV is
    all strings, so the reader has to notice `334` is a count and not a measurement.
    Without that check `n_obs` could come back wrong by one and the job stays green."""
    baseline, work = tree(tmp_path)
    patch(work, FIT, "BTC,ssvi_surface,14,11,334,", "BTC,ssvi_surface,14,11,335,")
    art = [a for a in repro.build(baseline, work)["artefacts"] if a["path"] == FIT][0]
    assert art["status"] == "drift"
    assert art["worst_fields"][0]["why"] == repro.INTEGRAL_WHY


def test_a_field_the_rebuild_drops_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, SUMMARY, '"n_quotes_chain": 786', '"n_quotes_chain_renamed": 786')
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "field no longer written" in json.dumps(receipt["artefacts"])


def test_a_field_only_the_rebuild_writes_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, SUMMARY, '"n_quotes_chain": 786', '"n_quotes_chain": 786, "surprise": 1')
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "field the pipeline does not write" in json.dumps(receipt["artefacts"])


def test_a_ladder_entry_the_rebuild_drops_is_drift(tmp_path):
    """The model ladder is a list, and its length is part of the result: six rungs
    becoming five means a fit was skipped, not rounded."""
    baseline, work = tree(tmp_path)
    p = work / SUMMARY
    data = json.loads(p.read_text())
    assert len(data["surface"]["ladder"]) == 6, "the fixture ladder moved"
    data["surface"]["ladder"].pop()
    p.write_text(json.dumps(data, indent=2) + "\n")
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "list length" in json.dumps(receipt["artefacts"])


def test_type_change_without_value_change_is_drift(tmp_path):
    """`14` and `14.0` are the same number and different results: one says the
    pipeline counted parameters, the other says it averaged them."""
    baseline, work = tree(tmp_path)
    patch(work, SUMMARY, '"n_params": 14', '"n_params": 14.0')
    assert repro.build(baseline, work)["verdict"] == "drift"


def test_a_non_finite_rebuild_is_drift_not_a_crash(tmp_path):
    """A pipeline that divides by a zero-width surface writes NaN into the artefact;
    NaN compares false against everything, so it must land in drift rather than
    either passing or raising inside the tolerance arithmetic."""
    baseline, work = tree(tmp_path)
    patch(work, SUMMARY, '"g_min": 0.252699', '"g_min": NaN')
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert repro.NOT_FINITE_WHY in json.dumps(receipt["artefacts"])


def test_equal_json_documents_with_reordered_keys_are_identical(tmp_path):
    """json.dumps emits insertion order; a rebuilt dict may well order differently."""
    baseline, work = tree(tmp_path)
    p = work / SUMMARY
    data = json.loads(p.read_text())
    p.write_text(json.dumps({k: data[k] for k in sorted(data)}, indent=2) + "\n")
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "identical"
    assert "key order or whitespace" in _detail(receipt, SUMMARY)


# ---- results/*.csv ----------------------------------------------------------

def test_csv_last_digit_flip_is_within_tolerance(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, FIT, "3.425357653072069", "3.425357653072070")
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "within-tolerance"
    assert "within one last digit" in _detail(receipt, FIT)


def test_csv_shorter_writing_of_the_same_number_is_within_tolerance(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, FIT, "0.252699", "0.25270")
    assert repro.build(baseline, work)["verdict"] == "within-tolerance"


def test_csv_change_beyond_the_last_digit_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, FIT, "3.425357653072069", "3.425357653072169")
    assert repro.build(baseline, work)["verdict"] == "drift"


def test_csv_row_swap_inside_one_base_is_drift(tmp_path):
    """Two BTC rows exchanging places keeps the first column intact, so only the
    model label gives it away — which is why labels are not tolerated."""
    baseline, work = tree(tmp_path)
    p = work / FIT
    lines = p.read_text().splitlines(keepends=True)
    lines[1], lines[2] = lines[2], lines[1]
    p.write_text("".join(lines))
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "labels and flags get no tolerance" in json.dumps(receipt["artefacts"])


def test_csv_row_swap_across_bases_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / FIT
    lines = p.read_text().splitlines(keepends=True)
    lines[1], lines[4] = lines[4], lines[1]
    p.write_text("".join(lines))
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "row label/order differs" in json.dumps(receipt["artefacts"])


def test_csv_renamed_column_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    patch(work, FIT, "rmse_vol_pts", "rmse_vol_points")
    assert repro.build(baseline, work)["verdict"] == "drift"


def test_csv_dropped_row_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / FIT
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:3]) + "".join(lines[4:]))
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "row count differs" in json.dumps(receipt["artefacts"])


@pytest.mark.parametrize("old,new", [
    ("ssvi_surface", "svi_surface"),          # a model name
    ("BTC,ssvi_surface,14,11,334,", "ETH,ssvi_surface,14,11,334,"),  # a base asset
    ("0.252699,True,", "0.252699,False,"),    # the butterfly-free flag
])
def test_csv_text_and_boolean_cells_get_no_tolerance(tmp_path, old, new):
    baseline, work = tree(tmp_path)
    patch(work, FIT, old, new)
    assert repro.build(baseline, work)["verdict"] == "drift", old


def test_two_empty_csvs_are_identical(tmp_path):
    baseline, work = tree(tmp_path)
    for root in (baseline, work):
        (root / FIT).write_text("")
    assert repro.build(baseline, work)["verdict"] == "identical"


# ---- results/*.parquet ------------------------------------------------------

def test_parquet_move_below_the_tolerance_is_within(tmp_path):
    """Full doubles have no last written digit to be one step of, so the grid is
    graded on relative distance instead: a re-summed risk-neutral density lands
    around 1e-16, a changed input lands far above 1e-12."""
    baseline, work = tree(tmp_path)
    p = work / GRID
    table = pq.read_table(p)
    q = table.column("q").to_numpy(zero_copy_only=False).astype("float64")
    bumped = q * (1 + 4e-13)
    assert np.max(np.abs(bumped - q) / np.abs(q)) < repro.PARQUET_RTOL
    field = table.schema.field("q")
    table = table.set_column(table.schema.get_field_index("q"), "q",
                             pa.chunked_array([pa.array(bumped, type=field.type)]))
    pq.write_table(table, p)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "within-tolerance"
    assert "byte-identical" not in _detail(receipt, GRID)


def test_parquet_value_move_beyond_the_tolerance_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    nudge_parquet(work / GRID, "q", 1 + 1e-6)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    art = [a for a in receipt["artefacts"] if a["path"] == GRID][0]
    assert "exceeds" in art["detail"]


def test_parquet_dropped_row_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    table = pq.read_table(work / GRID).slice(0, pq.read_table(work / GRID).num_rows - 1)
    pq.write_table(table, work / GRID)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "row count differs" in _detail(receipt, GRID)


def test_parquet_renamed_column_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    table = pq.read_table(work / GRID)
    names = [n if n != "q" else "risk_neutral_mass" for n in table.column_names]
    table = table.rename_columns(names)
    pq.write_table(table, work / GRID)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "columns differ" in _detail(receipt, GRID)


def test_parquet_string_column_change_is_drift(tmp_path):
    """The grid's `base` column is a label: relabelling BTC rows is not noise."""
    baseline, work = tree(tmp_path)
    table = pq.read_table(work / GRID)
    idx = table.schema.get_field_index("base")
    values = table.column("base").to_pylist()
    values[0] = "BTC "
    table = table.set_column(idx, "base", pa.array(values, type=table.schema.field("base").type))
    pq.write_table(table, work / GRID)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "non-numeric column" in _detail(receipt, GRID)


def test_parquet_nans_in_the_same_place_are_not_drift(tmp_path):
    """A zero-density tail is written as NaN, and NaN != NaN in float arithmetic;
    the comparator has to count matching positions as matching values."""
    baseline, work = tree(tmp_path)
    table = pq.read_table(work / GRID)
    idx = table.schema.get_field_index("q_flat")
    q = table.column("q_flat").to_numpy(zero_copy_only=False).astype("float64")
    n_nan = int(np.isnan(q).sum())
    if not n_nan:  # the committed grid has none; place one pair in both copies
        q[0] = np.nan
        field = table.schema.field("q_flat")
        table = table.set_column(idx, "q_flat", pa.array(q, type=field.type))
        pq.write_table(table, work / GRID)
        table = pq.read_table(baseline / GRID)
        q0 = table.column("q_flat").to_numpy(zero_copy_only=False).astype("float64")
        q0[0] = np.nan
        field0 = table.schema.field("q_flat")
        table = table.set_column(idx, "q_flat", pa.array(q0, type=field0.type))
        pq.write_table(table, baseline / GRID)
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "identical", receipt["artefacts"]


# ---- figures/ ---------------------------------------------------------------

def test_figure_with_same_geometry_and_new_bytes_is_allowed(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / FIG_TINY
    p.write_bytes(p.read_bytes() + b"\x00")
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "within-tolerance"
    assert "renderer metadata" in _detail(receipt, FIG_TINY)


def test_figure_with_new_pixel_size_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    p = work / FIG_GEOM
    raw = bytearray(p.read_bytes())
    assert repro.png_size(p) == (2163, 983), "the committed figure's geometry moved"
    raw[16:20] = (2162).to_bytes(4, "big")  # IHDR width
    p.write_bytes(bytes(raw))
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "pixel geometry differs" in _detail(receipt, FIG_GEOM)


def test_a_figure_that_stops_being_a_png_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    (work / FIG_GEOM).write_bytes(b"not a png")
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "not a readable PNG" in _detail(receipt, FIG_GEOM)


def test_a_committed_artefact_the_rebuild_drops_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    (work / FIT).unlink()
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "not regenerated" in json.dumps(receipt["artefacts"])


def test_an_artefact_only_the_rebuild_has_is_drift(tmp_path):
    baseline, work = tree(tmp_path)
    (work / "results" / "surprise.json").write_text("{}\n")
    assert repro.build(baseline, work)["verdict"] == "drift"


def test_a_snapshot_without_results_is_drift_not_a_vacuous_pass(tmp_path):
    baseline, work = tree(tmp_path)
    shutil.rmtree(baseline / "results")
    receipt = repro.build(baseline, work)
    assert receipt["verdict"] == "drift"
    assert "no results/ in the baseline snapshot" in json.dumps(receipt["artefacts"])


# ---- the CLI ---------------------------------------------------------------

def test_cli_exit_code_tracks_the_verdict(tmp_path):
    baseline, work = tree(tmp_path)
    assert repro.main(["--baseline", str(baseline), "--work", str(work)]) == 0
    patch(work, SUMMARY, '"n_quotes_chain": 786', '"n_quotes_chain": 785')
    assert repro.main(["--baseline", str(baseline), "--work", str(work)]) == 1
    out = tmp_path / "receipt.json"
    repro.main(["--baseline", str(baseline), "--work", str(work), "--out", str(out)])
    assert json.loads(out.read_text())["verdict"] == "drift"


def test_pipeline_seconds_is_recorded_for_the_runtime_claim(tmp_path):
    """Any runtime figure in the README is measured by this field, so it has to
    survive from the CLI into the JSON rather than live in prose."""
    baseline, work = tree(tmp_path)
    assert repro.build(baseline, work)["pipeline_seconds"] is None
    out = tmp_path / "receipt.json"
    repro.main(["--baseline", str(baseline), "--work", str(work), "--out", str(out),
                "--pipeline-seconds", "5.5"])
    assert json.loads(out.read_text())["pipeline_seconds"] == 5.5


def _detail(receipt: dict, path: str) -> str:
    return next(a["detail"] for a in receipt["artefacts"] if a["path"] == path)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
