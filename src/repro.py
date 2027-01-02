"""Receipt: does the pipeline regenerate the committed artefacts?

The CI ``reproduce`` job runs ``run_all.py``, which *overwrites* ``results/`` and
``figures/``. ``pytest`` after it therefore checks the regenerated files for
internal consistency only — it never sees what was committed, so it cannot
answer the question the job exists to answer. This module does:

    python -m src.repro --baseline baseline        # exit 1 on drift

Every artefact gets one of three verdicts, and the receipt takes the worst:

    identical         values written exactly as committed (same SHA-256, or a
                      key-order/whitespace difference and nothing else)
    within-tolerance  bytes differ, but no number moved more than one step in
                      its own last written digit, and no label did
    drift             anything else, including a changed count, date, column
                      set, row order, or a missing or unexpected file

The middle level is what makes the gate usable instead of fragile. Two numbers
that round to adjacent values at the precision the artefact was written with can
be one bit apart in the float underneath — the same libm-versus-glibc effect that
the ``same()`` helper in ``tests/test_frozen_inputs.py`` documents, where the
published ETH call/put parity p95 of 2.79e-11 came back as 1.48e-11 on a Linux
runner. A number written without a fractional digit gets no such allowance: the
tolerance is one step in a digit the value does not have. Strings, dates, flags,
column sets and row order are exact for the same reason — a quote count that
changes is a result change, not noise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RANK = {"identical": 0, "within-tolerance": 1, "drift": 2}


@dataclass
class Finding:
    """One artefact's verdict, with the evidence behind it."""

    path: str
    status: str
    detail: str
    sha_committed: str | None = None
    sha_rebuilt: str | None = None
    worst: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        out = {"path": self.path, "status": self.status, "detail": self.detail}
        if self.sha_committed:
            out["sha256_committed"] = self.sha_committed
        if self.sha_rebuilt:
            out["sha256_rebuilt"] = self.sha_rebuilt
        if self.worst:
            out["worst_fields"] = self.worst
        return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ulp(value: Decimal) -> Decimal:
    """One step in the last digit `value` was written with."""
    return Decimal(1).scaleb(value.as_tuple().exponent)


def _number(token: str) -> Decimal | None:
    try:
        return Decimal(token)
    except InvalidOperation:
        return None


def _is_integral(value: Decimal) -> bool:
    """Written without a fractional digit, so there is nothing to be one step of.

    NaN and infinity have a non-integer exponent, so they are not integral; they are
    also never within tolerance, which the caller checks with `is_finite`.
    """
    exp = value.as_tuple().exponent
    return isinstance(exp, int) and exp >= 0


INTEGRAL_WHY = "integral value: a count or label has no last fractional digit to be one step of"
LAST_STEP_WHY = "differs by more than one step in the last written digit"
NOT_FINITE_WHY = "the rebuild did not produce a finite number"


def _tolerated(x: Decimal, y: Decimal) -> bool:
    """Whether a difference between two written numbers is inside the allowance."""
    if not (x.is_finite() and y.is_finite()):
        return False
    if _is_integral(x) or _is_integral(y):
        return False
    return abs(x - y) <= max(_ulp(x), _ulp(y))


def _show(value) -> str:
    if isinstance(value, Decimal):
        return format(value, "f") if -6 < value.as_tuple().exponent <= 0 else str(value)
    if isinstance(value, (dict, list)):
        return f"<{type(value).__name__} len {len(value)}>"
    return json.dumps(value, default=str)


def _leaf_why(a, b) -> str:
    """Why a pair of differing leaves falls outside the documented allowance.

    Integers reach this as Python `int`s, since only floats are parsed as Decimal —
    which is what keeps a count out of the tolerance the message explains. A bare
    `float` here can only be the NaN or Infinity token, which json parses directly.
    """
    nums = [v if isinstance(v, Decimal)
            else Decimal(str(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
            for v in (a, b)]
    if nums[0] is None or nums[1] is None:
        return "labels, dates and flags get no tolerance"
    if not (nums[0].is_finite() and nums[1].is_finite()):
        return NOT_FINITE_WHY
    if _is_integral(nums[0]) or _is_integral(nums[1]):
        return INTEGRAL_WHY
    return LAST_STEP_WHY


# ---- results/*.json ---------------------------------------------------------

def diff_json(baseline: Path, rebuilt: Path, rel: str, max_worst: int = 8) -> Finding:
    """Compare two JSON documents leaf by leaf, precision-aware.

    ``parse_float=Decimal`` keeps the digits as written, so each value's own
    printed precision sets its tolerance instead of a hand-picked epsilon.
    """
    old = json.loads(baseline.read_text(), parse_float=Decimal)
    new = json.loads(rebuilt.read_text(), parse_float=Decimal)
    state = {"leaves": 0, "exact": 0, "allowed": 0, "nearest": {"field": "$", "tolerance_used": 0.0}}
    breaks: list[dict] = []

    def walk(a, b, path: str) -> Iterator[None]:
        if isinstance(a, dict) or isinstance(b, dict):
            if not (isinstance(a, dict) and isinstance(b, dict)):
                breaks.append({"field": path, "committed": _show(a), "rebuilt": _show(b),
                               "why": "container type changed"})
                return
            for key in sorted(set(a) | set(b), key=str):
                if key not in a:
                    breaks.append({"field": f"{path}.{key}", "committed": None,
                                   "rebuilt": _show(b[key]), "why": "field the pipeline does not write"})
                elif key not in b:
                    breaks.append({"field": f"{path}.{key}", "committed": _show(a[key]),
                                   "rebuilt": None, "why": "field no longer written"})
                else:
                    yield from walk(a[key], b[key], f"{path}.{key}")
            return
        if isinstance(a, list) or isinstance(b, list):
            if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
                breaks.append({"field": path, "committed": _show(a), "rebuilt": _show(b),
                               "why": "list length or type changed"})
                return
            for i, (x, y) in enumerate(zip(a, b)):
                yield from walk(x, y, f"{path}[{i}]")
            return
        state["leaves"] += 1
        if isinstance(a, Decimal) or isinstance(b, Decimal):
            if isinstance(a, Decimal) and isinstance(b, Decimal) and a.as_tuple() == b.as_tuple():
                state["exact"] += 1
                return
        elif type(a) is type(b) and a == b:
            state["exact"] += 1
            return
        if isinstance(a, Decimal) and isinstance(b, Decimal) and _tolerated(a, b):
            gap, tol = abs(a - b), max(_ulp(a), _ulp(b))
            state["allowed"] += 1
            frac = float(gap / tol)
            if frac >= state["nearest"]["tolerance_used"]:
                state["nearest"] = {"field": path, "committed": _show(a), "rebuilt": _show(b),
                                    "tolerance_used": frac}
            return
        breaks.append({"field": path, "committed": _show(a), "rebuilt": _show(b),
                       "why": _leaf_why(a, b)})

    list(walk(old, new, "$"))
    hashes_match = sha256(baseline) == sha256(rebuilt)
    if breaks:
        status, detail = "drift", f"{len(breaks)} field(s) outside tolerance"
    elif state["allowed"]:
        n = state["nearest"]
        status = "within-tolerance"
        moved = f"{n['tolerance_used']:.3g} of the allowance at {n['field']}"
        wording = (f"{state['allowed']} within one last digit (largest move {moved})"
                   if n["tolerance_used"] else
                   f"{state['allowed']} equal in value but re-formatted ({n['field']})")
        detail = f"{state['leaves']} fields: {state['exact']} as written, {wording}"
    else:
        status = "identical"
        detail = f"all {state['leaves']} fields equal as written"
        if not hashes_match:
            detail += " (bytes differ only in key order or whitespace)"
    return Finding(rel, status, detail, sha_committed=sha256(baseline),
                   sha_rebuilt=sha256(rebuilt), worst=breaks[:max_worst])


# ---- results/*.csv ----------------------------------------------------------

def diff_csv(baseline: Path, rebuilt: Path, rel: str, max_worst: int = 8) -> Finding:
    """Compare two CSVs cell by cell, without letting a parser normalise anything.

    Header, row count and row labels must match exactly; that is what stops a
    renamed or reordered column from hiding inside a numeric tolerance.
    """
    old_rows, new_rows = _rows(baseline), _rows(rebuilt)
    breaks: list[dict] = []
    state = {"cells": 0, "exact": 0, "allowed": 0}

    def cell(a: str, b: str, where: str) -> None:
        state["cells"] += 1
        if a == b:
            state["exact"] += 1
            return
        x, y = _number(a), _number(b)
        if x is not None and y is not None:
            if _tolerated(x, y):
                state["allowed"] += 1
                return
            why = (NOT_FINITE_WHY if not (x.is_finite() and y.is_finite()) else
                   INTEGRAL_WHY if _is_integral(x) or _is_integral(y) else LAST_STEP_WHY)
        else:
            why = "labels and flags get no tolerance"
        breaks.append({"field": where, "committed": a, "rebuilt": b, "why": why})

    if len(old_rows) != len(new_rows):
        breaks.append({"field": "shape", "committed": f"{len(old_rows)} rows",
                       "rebuilt": f"{len(new_rows)} rows", "why": "row count differs"})
    elif not old_rows:
        pass
    elif old_rows[0] != new_rows[0]:
        diff = [f"{a}->{b}" for a, b in zip(old_rows[0], new_rows[0]) if a != b]
        breaks.append({"field": "header", "committed": "; ".join(diff),
                       "rebuilt": f"{len(new_rows[0])} columns", "why": "column names differ"})
    else:
        head = old_rows[0]
        for r, (orow, nrow) in enumerate(zip(old_rows[1:], new_rows[1:]), start=1):
            if len(orow) != len(nrow):
                breaks.append({"field": f"row {r}", "committed": f"{len(orow)} fields",
                               "rebuilt": f"{len(nrow)} fields", "why": "field count differs"})
            elif orow[0] != nrow[0]:
                breaks.append({"field": f"row {r} key", "committed": orow[0],
                               "rebuilt": nrow[0], "why": "row label/order differs"})
            else:
                for c, (a, b) in enumerate(zip(orow, nrow)):
                    cell(a, b, f"row {r} col {head[c] if c < len(head) else c}")

    if breaks:
        status, detail = "drift", f"{len(breaks)} difference(s) outside tolerance"
    elif state["allowed"]:
        status = "within-tolerance"
        detail = (f"{state['cells']} cells: {state['exact']} as written, "
                  f"{state['allowed']} within one last digit")
    else:
        status, detail = "identical", f"all {state['cells']} cells equal as written"
    return Finding(rel, status, detail, sha_committed=sha256(baseline),
                   sha_rebuilt=sha256(rebuilt), worst=breaks[:max_worst])


def _rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as fh:
        return [row for row in csv.reader(fh)]


# ---- figures/*.png ----------------------------------------------------------

def png_size(path: Path) -> tuple[int, int] | None:
    """Width and height from the IHDR chunk (bytes 16..24 of any PNG)."""
    head = path.read_bytes()[:24]
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"))


def diff_figure(baseline: Path, rebuilt: Path, rel: str) -> Finding:
    """Figures are not byte-stable across renderer builds, so the gate is geometry.

    A committed figure that comes back at another pixel size means the plotting
    code changed what it draws; a same-size PNG whose bytes differ is recorded
    and allowed.
    """
    a, b = png_size(baseline), png_size(rebuilt)
    if b is None:
        return Finding(rel, "drift", f"rebuilt file is not a readable PNG ({rebuilt.stat().st_size} bytes)",
                       sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))
    if a != b:
        return Finding(rel, "drift", f"pixel geometry differs: committed {a}, rebuilt {b}",
                       sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))
    same_bytes = sha256(baseline) == sha256(rebuilt)
    return Finding(rel, "identical" if same_bytes else "within-tolerance",
                   f"{b[0]}x{b[1]} px, " + ("byte-identical" if same_bytes
                                            else "PNG bytes differ (renderer metadata, not gated)"),
                   sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))


# ---- results/*.parquet ------------------------------------------------------

PARQUET_RTOL = 1e-12  # ~4,500 x float64 epsilon near 1.0; see diff_parquet


def diff_parquet(baseline: Path, rebuilt: Path, rel: str, rtol: float = PARQUET_RTOL) -> Finding:
    """A columnar grid stores full doubles, so there is no last written digit to be
    one step of. Schema and row count are exact; float columns get a relative
    tolerance, and every other type is compared value by value.
    """
    a, b = pq.read_table(baseline), pq.read_table(rebuilt)
    names_a = [f.name for f in a.schema]
    if names_a != [f.name for f in b.schema]:
        return Finding(rel, "drift", f"columns differ: {names_a} vs {[f.name for f in b.schema]}",
                       sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))
    if a.num_rows != b.num_rows:
        return Finding(rel, "drift", f"row count differs: {a.num_rows} vs {b.num_rows}",
                       sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))
    worst, where = 0.0, ""
    for name in names_a:
        col_a, col_b = a[name], b[name]
        if pa.types.is_floating(col_a.type):
            x = col_a.to_numpy(zero_copy_only=False).astype("float64")
            y = col_b.to_numpy(zero_copy_only=False).astype("float64")
            both_nan = np.isnan(x) & np.isnan(y)
            scale = np.maximum(np.maximum(np.abs(x), np.abs(y)), np.finfo("float64").tiny)
            rel_diff = np.where(both_nan, 0.0, np.abs(x - y) / scale)
            i = int(np.argmax(rel_diff))
            if float(rel_diff[i]) > worst:
                worst, where = float(rel_diff[i]), f"{name}[{i}]"
        elif col_a.to_pylist() != col_b.to_pylist():
            return Finding(rel, "drift", f"non-numeric column {name!r} differs",
                           sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))
    label = f"{a.num_rows:,} rows x {len(names_a)} cols, worst relative move {worst:.3g}"
    if worst > rtol:
        return Finding(rel, "drift", f"{label} at {where} exceeds {rtol:g}",
                       sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))
    same_bytes = sha256(baseline) == sha256(rebuilt)
    return Finding(rel, "identical" if same_bytes else "within-tolerance",
                   label + (" (byte-identical)" if same_bytes else ""),
                   sha_committed=sha256(baseline), sha_rebuilt=sha256(rebuilt))


# ---- the receipt ------------------------------------------------------------

def build(baseline_dir: Path, work_dir: Path, *, max_worst: int = 8,
          pipeline_seconds: float | None = None) -> dict:
    """Compare a snapshot of the committed tree against a freshly built one."""
    findings: list[Finding] = []
    for group in ("results", "figures"):
        base = baseline_dir / group
        if not base.is_dir():
            findings.append(Finding(group, "drift", f"no {group}/ in the baseline snapshot"))
            continue
        for committed in sorted(base.rglob("*")):
            if not committed.is_file():
                continue
            rel = str(committed.relative_to(baseline_dir))
            rebuilt = work_dir / rel
            if not rebuilt.exists():
                findings.append(Finding(rel, "drift", "committed artefact not regenerated",
                                        sha_committed=sha256(committed)))
                continue
            if committed.suffix == ".json":
                findings.append(diff_json(committed, rebuilt, rel, max_worst))
            elif committed.suffix == ".csv":
                findings.append(diff_csv(committed, rebuilt, rel, max_worst))
            elif committed.suffix == ".parquet":
                findings.append(diff_parquet(committed, rebuilt, rel))
            elif committed.suffix == ".png":
                findings.append(diff_figure(committed, rebuilt, rel))
            else:
                same = sha256(committed) == sha256(rebuilt)
                findings.append(Finding(
                    rel, "identical" if same else "drift",
                    "byte-identical" if same else
                    "bytes differ and there is no reader for this format",
                    sha_committed=sha256(committed), sha_rebuilt=sha256(rebuilt)))
        extra = (work_dir / group)
        if extra.is_dir():
            for rebuilt in sorted(extra.rglob("*")):
                if rebuilt.is_file() and not (base / rebuilt.relative_to(extra)).exists():
                    findings.append(Finding(str(Path(group) / rebuilt.relative_to(extra)), "drift",
                                            "rebuild produced an artefact that is not committed"))

    worst = max((f.status for f in findings), key=RANK.__getitem__, default="drift")
    tally = {s: sum(1 for f in findings if f.status == s) for s in RANK}
    return {
        "verdict": worst,
        "summary": f"{len(findings)} artefacts: {tally['identical']} identical, "
                   f"{tally['within-tolerance']} within-tolerance, {tally['drift']} drift",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": _pkg("numpy"),
            "pandas": _pkg("pandas"),
            "commit": os.environ.get("GITHUB_SHA") or _git_head(),
        },
        "pipeline_seconds": pipeline_seconds,
        "inputs": _input_manifest(work_dir),
        "artefacts": [f.as_dict() for f in findings],
    }


def _pkg(name: str) -> str | None:
    try:
        return __import__(name).__version__
    except ImportError:
        return None


def _git_head() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        return None
    return out or None


def _input_manifest(work_dir: Path) -> dict | None:
    """The digests of the raw inputs the rebuild actually consumed."""
    for cand in (work_dir / "data" / "raw" / "manifest.json",
                 work_dir / "data" / "frozen" / "manifest.json"):
        if cand.exists():
            return json.loads(cand.read_text())
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare committed artefacts against a rebuild.")
    ap.add_argument("--baseline", required=True, type=Path,
                    help="snapshot of the committed results/ and figures/")
    ap.add_argument("--work", default=ROOT, type=Path, help="tree the pipeline just rebuilt")
    ap.add_argument("--out", type=Path, help="write the receipt JSON here")
    ap.add_argument("--pipeline-seconds", type=float, default=None,
                    help="wall clock the rebuild took, for the runtime claim in the README")
    args = ap.parse_args(argv)

    receipt = build(args.baseline, args.work, pipeline_seconds=args.pipeline_seconds)
    print(f"repro verdict: {receipt['verdict'].upper()} — {receipt['summary']}")
    for art in receipt["artefacts"]:
        if art["status"] != "identical":
            print(f"  {art['status']:17s} {art['path']}: {art['detail']}")
            for f in art.get("worst_fields", [])[:3]:
                print(f"      {f['field']}: {f['committed']!r} -> {f['rebuilt']!r} ({f['why']})")
    if args.out:
        args.out.write_text(json.dumps(receipt, indent=2, default=str) + "\n")
        print(f"  receipt -> {args.out}")
    return 0 if receipt["verdict"] != "drift" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
