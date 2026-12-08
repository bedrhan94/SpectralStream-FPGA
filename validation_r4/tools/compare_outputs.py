"""
Tolerance-aware comparison of regenerated analysis outputs with their archived reference copies (R5 runner v2).

Rules (external audit finding 4.5):
- Structure is compared exactly: the same keys, list lengths, CSV headers and row counts. A missing or additional record
  is always a failure; there is no tolerance for structure.
- Integers, strings, booleans and null are compared exactly (identifiers, counts, categories, decisions).
- Floating-point values pass when |new - ref| <= ABS_TOL + REL_TOL * |ref|.
  ABS_TOL = 1e-8 and REL_TOL = 1e-9. Justification: the analyses re-run the same seeded computations; across
  Python / NumPy / SciPy versions only the floating-point summation order and library kernels change. In double
  precision this moves results by a few units in the last places (the external environment observed at most
  1.21e-10 absolute). Every reported quantity is printed with at most four decimals, so a difference below 1e-8 cannot
  change any reported value. The tolerance is about 80 times above the observed cross-environment difference and
  about five orders of magnitude below the smallest printed unit.
- Every non-zero numerical difference is reported, also when it is inside the tolerance, with the maximum absolute
  and relative difference.
- Statistical decisions are checked separately and exactly: for every [lo, hi] interval whose key ends in "ci95", the
  side of zero on which it lies; for every key starting with "p_", whether p < 0.05; every boolean (for example
  "established", "defensible") exactly.
- Markdown reports: compared byte by byte. If they differ, numbers are compared token by token and pass only if every
  difference is a last-digit rounding flip (at most one unit of the printed precision) explained by a value within
  tolerance. Non-numeric text must be identical.
- Reference files are never modified. The caller supplies them read-only.
"""
import csv
import io
import json
import math
import re

ABS_TOL = 1e-8
REL_TOL = 1e-9
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


class Report:
    def __init__(self, name):
        self.name = name
        self.failures = []   # structural or exact mismatches, or out-of-tolerance values
        self.diffs = []      # every non-zero numerical difference (path, ref, new, abs, rel)
        self.decision_changes = []
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.exact_identical = False

    def num(self, path, ref, new):
        d = abs(new - ref)
        if d == 0 or (math.isnan(ref) and math.isnan(new)):
            return
        rel = d / abs(ref) if ref != 0 else math.inf
        self.diffs.append({"path": path, "ref": ref, "new": new, "abs": d, "rel": rel})
        self.max_abs = max(self.max_abs, d)
        if rel != math.inf:
            self.max_rel = max(self.max_rel, rel)
        if not d <= ABS_TOL + REL_TOL * abs(ref):
            self.failures.append(f"{path}: {ref!r} -> {new!r} (|d| {d:.3g} exceeds tolerance)")

    def ok(self):
        return not self.failures and not self.decision_changes

    def as_dict(self):
        return {"file": self.name, "pass": self.ok(), "byte_identical": self.exact_identical,
                "failures": self.failures, "decision_changes": self.decision_changes,
                "n_nonzero_numeric_diffs": len(self.diffs), "max_abs_diff": self.max_abs, "max_rel_diff": self.max_rel,
                "nonzero_diffs": self.diffs[:200]}


def _isfloat(x):
    return isinstance(x, float)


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
            rep.failures.append(f"{path}: integer {ref} -> {new}")
        return
    if isinstance(ref, (int, float)) and isinstance(new, (int, float)):
        if isinstance(ref, int) != isinstance(new, int):
            rep.failures.append(f"{path}: numeric type {type(ref).__name__} -> {type(new).__name__}")
            return
        rep.num(path, float(ref), float(new))
        return
    rep.failures.append(f"{path}: unsupported or mismatched types {type(ref).__name__} / {type(new).__name__}")


def _decision(key, ref, new, rep, path):
    key = str(key)
    if key.endswith("ci95") and isinstance(ref, list) and isinstance(new, list) and len(ref) == 2 == len(new) \
            and all(isinstance(v, (int, float)) for v in ref + new):
        side = lambda iv: "above 0" if iv[0] > 0 else "below 0" if iv[1] < 0 else "contains 0"  # noqa: E731
        if side(ref) != side(new):
            rep.decision_changes.append(f"{path}: interval {side(ref)} -> {side(new)}")
    if key.startswith("p_") and isinstance(ref, (int, float)) and isinstance(new, (int, float)) \
            and not isinstance(ref, bool):
        if (ref < 0.05) != (new < 0.05):
            rep.decision_changes.append(f"{path}: p < 0.05 {ref < 0.05} -> {new < 0.05}")


def _cell(s):
    if re.fullmatch(r"[-+]?\d+", s):
        return int(s)
    try:
        if re.fullmatch(r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?|[-+]?(nan|inf)", s, re.I):
            return float(s)
    except ValueError:
        pass
    return s


def cmp_csv(ref_text, new_text, rep):
    r = list(csv.reader(io.StringIO(ref_text)))
    n = list(csv.reader(io.StringIO(new_text)))
    if not r or not n or r[0] != n[0]:
        rep.failures.append("CSV header differs")
        return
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
            cx, cy = _cell(x), _cell(y)
            p = f"row {i} col {r[0][j]}"
            if isinstance(cx, float) and isinstance(cy, (int, float)) or isinstance(cy, float) and isinstance(cx, (int, float)):
                rep.num(p, float(cx), float(cy))
            else:
                rep.failures.append(f"{p}: {x!r} -> {y!r}")


def cmp_text_numbers(ref_text, new_text, rep):
    rt, nt = NUM.split(ref_text), NUM.split(new_text)
    rn, nn = NUM.findall(ref_text), NUM.findall(new_text)
    if rt != nt or len(rn) != len(nn):
        rep.failures.append("non-numeric text differs")
        return
    for i, (a, b) in enumerate(zip(rn, nn)):
        if a == b:
            continue
        dec = len(a.split(".")[1]) if "." in a and "e" not in a.lower() else 0
        d = abs(float(a) - float(b))
        rep.diffs.append({"path": f"token {i}", "ref": a, "new": b, "abs": d,
                          "rel": d / abs(float(a)) if float(a) else math.inf, "kind": "printed-number difference"})
        # A printed decimal may flip by one unit of its last digit when the underlying value (checked with tolerance
        # in the JSON / CSV sources) lies at a rounding boundary. Integers and larger changes always fail.
        if dec == 0 or d > 10 ** (-dec) * 1.0000001:
            rep.failures.append(f"token {i}: {a} -> {b} (more than a last-digit rounding flip)")


def compare_file(name, ref_bytes, new_bytes):
    rep = Report(name)
    if ref_bytes == new_bytes:
        rep.exact_identical = True
        return rep
    if name.endswith(".json"):
        cmp_json(json.loads(ref_bytes), json.loads(new_bytes), rep)
    elif name.endswith(".csv"):
        cmp_csv(ref_bytes.decode(), new_bytes.decode(), rep)
    else:
        cmp_text_numbers(ref_bytes.decode(), new_bytes.decode(), rep)
    return rep
