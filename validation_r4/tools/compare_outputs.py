"""
Tolerance-aware comparison of regenerated analysis outputs with their archived reference copies (R5 runner v2;
comparator revision 3 of 2026-12-09). Revision 2 corrected four defects of revision 1 (listed at the end); revision 3
requires exact byte equality for Markdown reports.

Rules:
- Structure is compared exactly: the same keys, list lengths, CSV headers and row counts. A missing or additional record
  is always a failure; there is no tolerance for structure.
- Integers, strings, booleans and null are compared exactly (identifiers, counts, categories, decisions). A value that
  changes between an integer and a floating-point number is a failure.
- Non-finite values (NaN, +Infinity, -Infinity) are compared by class, never with the tolerance: they pass only when
  both values are the same non-finite value (NaN with NaN, +Inf with +Inf, -Inf with -Inf). A non-finite value never
  matches a finite value.
- Finite floating-point values pass when |new - ref| <= ABS_TOL + REL_TOL * |ref|, with ABS_TOL = 1e-8 and
  REL_TOL = 1e-9. Justification: the analyses re-run the same seeded computations; across Python / NumPy / SciPy
  versions only the floating-point summation order and library kernels change. In double precision this moves results
  by a few units in the last places (the external environment observed at most 1.21e-10 absolute). Every reported
  quantity is printed with at most four decimals, so a difference below 1e-8 cannot change any reported value.
- CSV schemas (INT_COLUMNS) declare the integer fields of each record file (M20K blocks, cycle counts, tile and frame
  counts, measured cycles, words, seeds, ...). Every cell of such a column, in the reference and in the regenerated
  file, must be an integer literal (or empty in both files); values are compared exactly, so 80 -> 80.0 and 80 -> 81
  both fail. A declared column that is missing from the header is a failure. In undeclared columns, a change between
  an integer literal and a decimal literal is also a failure.
- Every non-zero numerical difference is reported, also when it is inside the tolerance. max_abs_diff is the largest
  absolute difference of any compared number, including integers and numbers printed in Markdown; it is "inf" when a
  finite value meets an infinite one. NaN mismatches are counted separately (their difference is undefined).
- Statistical decisions are checked separately and exactly: for every [lo, hi] interval whose key ends in "ci95", the
  side of zero on which it lies; for every key starting with "p_", whether p < ALPHA (0.05); every boolean exactly.
- Markdown reports (and any other text output) must be byte-identical to the reference. There is no tolerance and no
  rounding-flip exception: revision 2 accepted a one-unit last-digit change when any value of the companion
  structured outputs lay near the rounding boundary, and such a value need not be the one the printed number came
  from. All three Markdown outputs of the R4 analyses reproduce byte-identically, so the exception is not needed.
  When a text output differs, its numeric tokens are still compared for the report (max_abs_diff, every difference),
  but the file fails in every case. The companions argument of compare_file is accepted for interface compatibility
  and ignored.
- Reference files are never modified. The caller supplies them read-only.

Defects of revision 1 corrected here: (1) +/-Infinity compared with a finite value passed, because the tolerance
ABS_TOL + REL_TOL * |inf| is infinite; (2) a one-unit difference of the last printed digit in Markdown (for example
0.05 -> 0.06) was accepted without evidence that it is a rounding flip; (3) max_abs_diff ignored integer, Markdown and
NaN differences, so it could report 0 for a failing file; (4) an integer CSV field rewritten as a decimal (for example
80 -> 80.0) passed through the floating-point path, and no schema declared the integer fields.
"""
import csv
import io
import json
import math
import re
from pathlib import PurePosixPath

ABS_TOL = 1e-8
REL_TOL = 1e-9
ALPHA = 0.05
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
INT_LIT = re.compile(r"[-+]?\d+")
FLOAT_LIT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf|infinity)", re.I)

# Integer fields of the R4 record files (by file name), written as integer literals. Checked in the reference and in
# the regenerated file. Real-valued columns are not listed: in runs.csv the predicted cycles (pred) and the error (err)
# are fractional for reduced-rate periodic arrivals, while the measured cycles (meas) are integers.
INT_COLUMNS = {
    "per_compile.csv": ["seed", "pred_point", "pred_upper", "fitter_m20k", "error", "alms", "dsps", "n_tiles", "tf",
                        "buffers", "compile_sec", "fitter_phys_m20k"],
    "per_array.csv": ["seed", "depth", "width", "pred_blocks", "b_max", "fitter_blocks", "rom_margin"],
    "runs.csv": ["image", "arr_seed", "stall_seed", "core_cycles_at_abort", "buffers", "tf", "n_tiles", "meas",
                 "buffer_violations", "ext_conflict", "src_max_queue", "src_starved", "src_backpressured",
                 "src_stall_cycles", "in_stall", "core_wait", "stream_wait", "overlap", "words"],
}


def _jsonable(x):
    return x if not isinstance(x, float) or math.isfinite(x) else str(x)


class Report:
    def __init__(self, name):
        self.name = name
        self.failures = []   # structural or exact mismatches, schema violations, out-of-tolerance values
        self.diffs = []      # every non-zero numerical difference (path, ref, new, abs, rel)
        self.decision_changes = []
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.nan_mismatches = 0
        self.exact_identical = False
        self.schema_columns = []

    def record(self, path, ref, new, kind="value"):
        """Record a numerical difference and update max_abs / max_rel (no pass/fail decision)."""
        if isinstance(ref, int) and isinstance(new, int):
            d = float(abs(new - ref))
            rel = d / abs(ref) if ref else math.inf
        else:
            fr, fn = float(ref), float(new)
            d = abs(fn - fr)
            rel = d / abs(fr) if fr != 0.0 and math.isfinite(fr) else math.inf
        if math.isnan(d):
            self.nan_mismatches += 1
        else:
            self.max_abs = max(self.max_abs, d)
            if math.isfinite(rel):
                self.max_rel = max(self.max_rel, rel)
        self.diffs.append({"path": path, "ref": _jsonable(ref), "new": _jsonable(new), "abs": _jsonable(d),
                           "rel": _jsonable(rel), "kind": kind})

    def num(self, path, ref, new):
        ref, new = float(ref), float(new)
        if not (math.isfinite(ref) and math.isfinite(new)):
            if (math.isnan(ref) and math.isnan(new)) or ref == new:
                return                                   # the same non-finite value
            self.record(path, ref, new, "non-finite")
            self.failures.append(f"{path}: {ref!r} -> {new!r} (non-finite value does not match)")
            return
        if new == ref:
            return
        self.record(path, ref, new)
        if not abs(new - ref) <= ABS_TOL + REL_TOL * abs(ref):
            self.failures.append(f"{path}: {ref!r} -> {new!r} (|d| {abs(new - ref):.3g} exceeds tolerance)")

    def ok(self):
        return not self.failures and not self.decision_changes

    def as_dict(self):
        return {"file": self.name, "pass": self.ok(), "byte_identical": self.exact_identical,
                "failures": self.failures, "decision_changes": self.decision_changes,
                "n_nonzero_numeric_diffs": len(self.diffs), "max_abs_diff": _jsonable(float(self.max_abs)),
                "max_rel_diff": _jsonable(float(self.max_rel)), "nan_mismatches": self.nan_mismatches,
                "schema_integer_columns": self.schema_columns, "nonzero_diffs": self.diffs[:200]}


def cmp_json(ref, new, rep, path="$"):
    if isinstance(ref, bool) or isinstance(new, bool) or ref is None or new is None or isinstance(ref, str):
        if type(ref) is not type(new) or ref != new:
            rep.failures.append(f"{path}: {ref!r} -> {new!r}")
        return
    if isinstance(ref, dict):
        if not isinstance(new, dict):
            rep.failures.append(f"{path}: type {type(ref).__name__} -> {type(new).__name__}")
            return
        for k in sorted(set(ref) | set(new)):
            if k not in new:
                rep.failures.append(f"{path}.{k}: missing in regenerated output")
            elif k not in ref:
                rep.failures.append(f"{path}.{k}: additional record in regenerated output")
            else:
                cmp_json(ref[k], new[k], rep, f"{path}.{k}")
                _decision(k, ref[k], new[k], rep, f"{path}.{k}")
        return
    if isinstance(ref, list):
        if not isinstance(new, list) or len(ref) != len(new):
            rep.failures.append(f"{path}: list length {len(ref)} -> {len(new) if isinstance(new, list) else type(new).__name__}")
            return
        for i, (a, b) in enumerate(zip(ref, new)):
            cmp_json(a, b, rep, f"{path}[{i}]")
        return
    if isinstance(ref, int) and isinstance(new, int):
        if ref != new:
            rep.record(path, ref, new, "integer")
            rep.failures.append(f"{path}: integer {ref} -> {new}")
        return
    if isinstance(ref, (int, float)) and isinstance(new, (int, float)):
        if isinstance(ref, int) != isinstance(new, int):
            rep.record(path, ref, new, "numeric type change")
            rep.failures.append(f"{path}: numeric type {type(ref).__name__} -> {type(new).__name__}")
            return
        rep.num(path, ref, new)
        return
    rep.failures.append(f"{path}: unsupported or mismatched types {type(ref).__name__} / {type(new).__name__}")


def _decision(key, ref, new, rep, path):
    key = str(key)
    if key.endswith("ci95") and isinstance(ref, list) and isinstance(new, list) and len(ref) == 2 == len(new) \
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ref + new):
        side = lambda iv: "above 0" if iv[0] > 0 else "below 0" if iv[1] < 0 else "contains 0"  # noqa: E731
        if side(ref) != side(new):
            rep.decision_changes.append(f"{path}: interval {side(ref)} -> {side(new)}")
    if key.startswith("p_") and isinstance(ref, (int, float)) and isinstance(new, (int, float)) \
            and not isinstance(ref, bool) and not isinstance(new, bool):
        if (ref < ALPHA) != (new < ALPHA):
            rep.decision_changes.append(f"{path}: p < {ALPHA} {ref < ALPHA} -> {new < ALPHA}")


def _cell(s):
    t = s.strip()
    if INT_LIT.fullmatch(t):
        return int(t)
    if FLOAT_LIT.fullmatch(t):
        return float(t)
    return s


def _integral(s):
    """Value of an integer-schema cell, or None if the cell is not an integer literal."""
    t = s.strip()
    return int(t) if INT_LIT.fullmatch(t) else None


def _schema(name, header, rows_ref, rows_new, rep):
    cols = INT_COLUMNS.get(PurePosixPath(name).name)
    if not cols:
        return set()
    idx = {}
    for c in cols:
        if c not in header:
            rep.failures.append(f"schema: integer column {c!r} missing from header")
        else:
            idx[c] = header.index(c)
    rep.schema_columns = sorted(idx)
    for label, rows in (("reference", rows_ref), ("regenerated", rows_new)):
        for i, row in enumerate(rows, 1):
            for c, j in idx.items():
                if j < len(row) and row[j].strip() != "" and _integral(row[j]) is None:
                    rep.failures.append(f"schema: {label} row {i} col {c}: {row[j]!r} is not an integer")
    return set(idx.values())


def cmp_csv(ref_text, new_text, rep, name="x.csv"):
    r = list(csv.reader(io.StringIO(ref_text)))
    n = list(csv.reader(io.StringIO(new_text)))
    if not r or not n or r[0] != n[0]:
        rep.failures.append("CSV header differs")
        return
    int_idx = _schema(name, r[0], r[1:], n[1:], rep)
    if len(r) != len(n):
        rep.failures.append(f"CSV row count {len(r) - 1} -> {len(n) - 1}")
        return
    for i, (a, b) in enumerate(zip(r[1:], n[1:]), 1):
        if len(a) != len(b):
            rep.failures.append(f"row {i}: column count {len(a)} -> {len(b)}")
            continue
        for j, (x, y) in enumerate(zip(a, b)):
            if x == y:
                continue
            p = f"row {i} col {r[0][j]}"
            if j in int_idx:
                vx, vy = _integral(x), _integral(y)
                if vx is None or vy is None:
                    if (x.strip() == "") != (y.strip() == ""):
                        rep.failures.append(f"{p}: {x!r} -> {y!r} (empty / non-empty integer field)")
                    fx, fy = _cell(x), _cell(y)  # non-integer literals are already reported by the schema check
                    if isinstance(fx, (int, float)) and isinstance(fy, (int, float)) and float(fx) != float(fy):
                        rep.record(p, fx, fy, "integer field")
                    continue
                if vx != vy:
                    rep.record(p, vx, vy, "integer")
                    rep.failures.append(f"{p}: integer {vx} -> {vy}")
                continue
            cx, cy = _cell(x), _cell(y)
            if isinstance(cx, int) and isinstance(cy, int):
                rep.record(p, cx, cy, "integer")
                rep.failures.append(f"{p}: integer {cx} -> {cy}")
            elif isinstance(cx, (int, float)) and isinstance(cy, (int, float)):
                if isinstance(cx, int) != isinstance(cy, int):
                    rep.record(p, cx, cy, "numeric type change")
                    rep.failures.append(f"{p}: {x!r} -> {y!r} (integer / decimal literal changed)")
                else:
                    rep.num(p, cx, cy)
            else:
                rep.failures.append(f"{p}: {x!r} -> {y!r}")


def cmp_text_exact(ref_text, new_text, rep):
    """Text outputs must be byte-identical (checked by the caller). This only explains the difference: numeric tokens
    are compared for the report, and the file fails in every case."""
    rep.failures.append("text output differs from the reference (exact byte equality required)")
    rt, nt = NUM.split(ref_text), NUM.split(new_text)
    rn, nn = NUM.findall(ref_text), NUM.findall(new_text)
    if rt != nt or len(rn) != len(nn):
        rep.failures.append("non-numeric text differs")
        return
    for i, (a, b) in enumerate(zip(rn, nn)):
        if a != b:
            rep.record(f"token {i}", float(a), float(b), "printed number")
            rep.failures.append(f"token {i}: {a} -> {b}")


def compare_file(name, ref_bytes, new_bytes, companions=()):
    """companions: accepted for interface compatibility and ignored (text outputs require exact bytes)."""
    rep = Report(name)
    if ref_bytes == new_bytes:
        rep.exact_identical = True
        if name.endswith(".csv"):                # the schema applies to identical files as well
            rows = list(csv.reader(io.StringIO(ref_bytes.decode())))
            if rows:
                _schema(name, rows[0], rows[1:], [], rep)
        return rep
    if name.endswith(".json"):
        cmp_json(json.loads(ref_bytes), json.loads(new_bytes), rep)
    elif name.endswith(".csv"):
        cmp_csv(ref_bytes.decode(), new_bytes.decode(), rep, name)
    else:
        cmp_text_exact(ref_bytes.decode(), new_bytes.decode(), rep)
    return rep
