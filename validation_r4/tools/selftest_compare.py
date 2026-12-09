"""
Regression self-test of compare_outputs.py (revision 2). Shows that the checker accepts cross-environment
floating-point noise and genuine last-digit rounding flips, and rejects materially wrong values, non-finite values
that do not match, integer and type changes, schema violations, missing or extra records, changed decisions and
unexplained Markdown differences. Every case has an expected outcome (positive cases must pass, negative cases must
fail); some cases also check the reported max_abs_diff and NaN count. Uses the archived R4 outputs as the base (read
only); every perturbation is applied to an in-memory copy.

Usage: python selftest_compare.py <dir containing results/ (research tree) or records/ (validation_r4/)>
Exit 0 if every case behaves as expected.
"""
import copy
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_outputs as CO  # noqa: E402

base = Path(sys.argv[1])
sub = "results" if (base / "results/ml/stats_r4.json").exists() else "records"   # research tree or validation_r4/
stats = json.loads((base / sub / "ml/stats_r4.json").read_text())
pc = (base / sub / "memory/per_compile.csv").read_text()
pa = (base / sub / "memory/per_array.csv").read_text()
rc = (base / sub / "cycles/runs.csv").read_text()
md = (base / sub / "cycles/summary.md").read_text()
B = lambda o: json.dumps(o, indent=1).encode()   # noqa: E731
B2 = lambda o: json.dumps(o).encode()            # noqa: E731  (other formatting: forces the value-by-value path)
PC, PA, RC = "results/memory/per_compile.csv", "results/memory/per_array.csv", "results/cycles/runs.csv"
cases = []


def case(name, ref, new, expect_pass, fname="x.json", companions=(), check=None):
    r = CO.compare_file(fname, ref, new, companions)
    d = r.as_dict()
    ok = r.ok() == expect_pass
    extra = None
    if check is not None:
        extra = check(d)
        ok = ok and extra
    cases.append({"case": name, "kind": "positive" if expect_pass else "negative",
                  "expected": "pass" if expect_pass else "fail", "observed": "pass" if r.ok() else "fail",
                  "extra_check": extra, "as_expected": ok, "failures": r.failures[:3],
                  "decision_changes": r.decision_changes[:3], "nonzero_diffs": len(r.diffs),
                  "max_abs": d["max_abs_diff"], "nan_mismatches": r.nan_mismatches})


def csv_set(text, row, col, value):
    rows = text.splitlines(keepends=True)
    hdr = rows[0].rstrip("\r\n").split(",")
    cells = rows[row].rstrip("\r\n").split(",")
    old = cells[hdr.index(col)]
    cells[hdr.index(col)] = value(old) if callable(value) else value
    rows[row] = ",".join(cells) + "\n"
    return "".join(rows)


# --- JSON: structure, identifiers, tolerance (revision-1 cases, kept)
c0 = stats["contrasts_5_9_R4P"][1]
case("identical JSON", B(stats), B(stats), True)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["mean"] += 1.21e-10
case("float noise 1.21e-10 (observed cross-environment)", B(stats), B(s), True)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["two_level_boot_ci95"][0] += 5e-9
case("float noise 5e-9 in an interval bound", B(stats), B(s), True)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["mean"] += 1e-3
case("material float change 1e-3 (max_abs reported)", B(stats), B(s), False,
     check=lambda d: abs(d["max_abs_diff"] - 1e-3) < 1e-12)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["mean"] += 1e-7
case("float change 1e-7 (above tolerance)", B(stats), B(s), False)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["established"] = not c0["established"]
case("decision flag flipped", B(stats), B(s), False)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["t_ci95"] = [0.01, 2.0]
case("interval moved to exclude zero", B(stats), B(s), False)
s = copy.deepcopy(stats); del s["contrasts_5_9_R4P"][1]
case("record removed", B(stats), B(s), False)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["extra"] = 1
case("additional field", B(stats), B(s), False)
s = copy.deepcopy(stats); s["n_val"] += 1
case("integer count changed (max_abs = 1)", B(stats), B(s), False, check=lambda d: d["max_abs_diff"] == 1.0)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["a"] = "F/dense/w8a8"
case("identifier changed", B(stats), B(s), False)

# --- JSON: non-finite values (defect 1)
for nm, a, b, exp in [("+Inf vs +Inf", math.inf, math.inf, True), ("-Inf vs -Inf", -math.inf, -math.inf, True),
                      ("NaN vs NaN", math.nan, math.nan, True), ("+Inf vs 1e308", math.inf, 1e308, False),
                      ("1.0 vs +Inf", 1.0, math.inf, False), ("+Inf vs -Inf", math.inf, -math.inf, False),
                      ("-Inf vs -1e308", -math.inf, -1e308, False)]:
    case(f"JSON {nm}", B({"v": a, "w": 1.5}), B2({"v": b, "w": 1.5}), exp)
case("JSON +Inf vs finite reports max_abs_diff 'inf'", B({"v": math.inf}), B2({"v": 2.0}), False,
     check=lambda d: d["max_abs_diff"] == "inf")
case("JSON NaN vs 0.0 (NaN mismatch counted)", B({"v": math.nan}), B2({"v": 0.0}), False,
     check=lambda d: d["nan_mismatches"] == 1)
case("JSON 0.0 vs NaN", B({"v": 0.0}), B2({"v": math.nan}), False)

# --- JSON: integer / float typing, significance threshold
case("JSON integer 1 -> float 1.0", B({"n": 1}), B2({"n": 1.0}), False)
case("JSON integer 5 -> 7 (max_abs = 2)", B({"n": 5}), B2({"n": 7}), False, check=lambda d: d["max_abs_diff"] == 2.0)
case("JSON p_holm 0.049 -> 0.051 (decision change)", B({"p_holm": 0.049}), B2({"p_holm": 0.051}), False)
case("JSON p_holm 0.049 -> 0.049 + 5e-11 (noise)", B({"p_holm": 0.049}), B2({"p_holm": 0.049 + 5e-11}), True)
case("JSON p_holm 0.06 -> 0.07 (no crossing, above tolerance)", B({"p_holm": 0.06}), B2({"p_holm": 0.07}), False)

# --- CSV: structure, tolerance, schema (defect 4)
rows = pc.splitlines(keepends=True)
case("CSV per_compile identical (reference satisfies the schema)", pc.encode(), pc.encode(), True, PC,
     check=lambda d: len(d["schema_integer_columns"]) == len(CO.INT_COLUMNS["per_compile.csv"]))
case("CSV per_array identical (reference satisfies the schema)", pa.encode(), pa.encode(), True, PA,
     check=lambda d: len(d["schema_integer_columns"]) == len(CO.INT_COLUMNS["per_array.csv"]))
case("CSV runs identical (reference satisfies the schema)", rc.encode(), rc.encode(), True, RC,
     check=lambda d: len(d["schema_integer_columns"]) == len(CO.INT_COLUMNS["runs.csv"]))
case("CSV row removed", pc.encode(), "".join(rows[:-1]).encode(), False, PC)
case("CSV row added", pc.encode(), (pc + rows[-1]).encode(), False, PC)
case("CSV float noise 1e-12", pc.encode(), csv_set(pc, 1, "restricted_fmax", lambda v: repr(float(v) + 1e-12)).encode(),
     True, PC)
case("CSV float change 0.5 MHz", pc.encode(), csv_set(pc, 1, "restricted_fmax", lambda v: repr(float(v) + 0.5)).encode(),
     False, PC)
case("CSV float -> inf", pc.encode(), csv_set(pc, 1, "restricted_fmax", "inf").encode(), False, PC)
case("CSV integer M20K changed (max_abs = 1)", pc.encode(),
     csv_set(pc, 1, "fitter_m20k", lambda v: str(int(v) + 1)).encode(), False, PC, check=lambda d: d["max_abs_diff"] == 1.0)
case("CSV integer M20K 53 -> 53.0 (integer written as decimal)", pc.encode(),
     csv_set(pc, 1, "fitter_m20k", lambda v: v + ".0").encode(), False, PC)
case("CSV integer M20K 53 -> 53.5 (schema violation)", pc.encode(),
     csv_set(pc, 1, "fitter_m20k", lambda v: v + ".5").encode(), False, PC)
case("CSV tile count -> 'nan'", pc.encode(), csv_set(pc, 1, "n_tiles", "nan").encode(), False, PC)
bad_ref = csv_set(pc, 1, "alms", lambda v: v + ".25")
case("CSV reference itself violates the schema (identical files)", bad_ref.encode(), bad_ref.encode(), False, PC)
hdr_renamed = pc.replace("fitter_m20k", "fitter_m20k_x", 1)
case("CSV declared integer column missing from header", hdr_renamed.encode(), hdr_renamed.encode(), False, PC)
case("CSV runs cycle count meas +1 (max_abs = 1)", rc.encode(), csv_set(rc, 1, "meas", lambda v: str(int(v) + 1)).encode(),
     False, RC, check=lambda d: d["max_abs_diff"] == 1.0)
case("CSV runs measured cycles 936029 -> 936029.0 (integer written as decimal)", rc.encode(),
     csv_set(rc, 1, "meas", lambda v: v + ".0").encode(), False, RC)
case("CSV runs predicted cycles (real-valued column) noise 1e-9", rc.encode(),
     csv_set(rc, 1, "pred", lambda v: repr(float(v) + 1e-9)).encode(), True, RC)
case("CSV runs frames: image index changed", rc.encode(), csv_set(rc, 1, "image", lambda v: str(int(v) + 1)).encode(),
     False, RC)
case("CSV without schema: integer literal -> decimal literal", b"a,b\n1,2\n", b"a,b\n1.0,2\n", False, "x.csv")
case("CSV without schema: NaN written as nan / NaN", b"a,b\nnan,2\n", b"a,b\nNaN,2\n", True, "x.csv")
case("CSV without schema: inf vs 1e308", b"a\ninf\n", b"a\n1e308\n", False, "x.csv")

# --- Markdown (defects 2 and 3)
case("Markdown identical", md.encode(), md.encode(), True, "x.md")
case("Markdown number changed by 2 units", md.encode(), md.replace("2.263", "2.265", 1).encode(), False, "x.md")
case("Markdown text changed", md.encode(), md.replace("bernoulli", "bernoully", 1).encode(), False, "x.md")
case("Markdown 0.05 -> 0.06 without structured evidence (max_abs = 0.01)", b"p = 0.05\n", b"p = 0.06\n", False, "x.md",
     check=lambda d: abs(d["max_abs_diff"] - 0.01) < 1e-12)
case("Markdown 0.05 -> 0.06 with a structured value 0.0551 (not at the boundary)", b"p = 0.05\n", b"p = 0.06\n", False,
     "x.md", companions=[0.0551])
case("Markdown 0.05 -> 0.06 with a structured value 0.055 (rounding boundary)", b"p = 0.05\n", b"p = 0.06\n", True,
     "x.md", companions=[0.055 + 2e-9])
case("Markdown 0.049 -> 0.050 crossing alpha, even at the boundary", b"p = 0.049\n", b"p = 0.050\n", False, "x.md",
     companions=[0.0495])
case("Markdown percentage 12.34 -> 12.35 with value 0.12345 (boundary, scaled)", b"OA 12.34 %\n", b"OA 12.35 %\n",
     True, "x.md", companions=[0.12345])
case("Markdown 0.12 -> 0.14 (two units)", b"x 0.12\n", b"x 0.14\n", False, "x.md", companions=[0.13])
case("Markdown precision change 0.120 -> 0.12", b"x 0.120\n", b"x 0.12\n", False, "x.md", companions=[0.12])
case("Markdown integer 96 -> 97", b"96 frames\n", b"97 frames\n", False, "x.md", companions=[96.5])
case("Markdown 0,05 -> 0,06 (decimal comma read as two integers)", b"p 0,05\n", b"p 0,06\n", False, "x.md",
     companions=[0.055])

ok = all(c["as_expected"] for c in cases)
summary = {"all_as_expected": ok, "n_cases": len(cases),
           "positive": sum(c["kind"] == "positive" for c in cases), "negative": sum(c["kind"] == "negative" for c in cases),
           "not_as_expected": [c["case"] for c in cases if not c["as_expected"]], "cases": cases}
print(json.dumps(summary, indent=1))
sys.exit(0 if ok else 1)
