"""
Self-test of compare_outputs.py: shows that the checker accepts cross-environment floating-point noise and rejects
materially wrong values, missing or extra records and changed decisions. Uses the archived R4 outputs as the base
(read only); every perturbation is applied to an in-memory copy.

Usage: python selftest_compare.py <dir containing results/ml/stats_r4.json, results/memory/per_compile.csv,
                                     results/cycles/summary.md>
Exit 0 if every case behaves as expected.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_outputs as CO  # noqa: E402

base = Path(sys.argv[1])
sub = "results" if (base / "results/ml/stats_r4.json").exists() else "records"   # research tree or validation_r4/
stats = json.loads((base / sub / "ml/stats_r4.json").read_text())
pc = (base / sub / "memory/per_compile.csv").read_text()
md = (base / sub / "cycles/summary.md").read_text()
B = lambda o: json.dumps(o, indent=1).encode()  # noqa: E731
cases = []


def case(name, ref, new, expect_pass, fname="x.json"):
    r = CO.compare_file(fname, ref, new)
    ok = r.ok() == expect_pass
    cases.append({"case": name, "expected": "pass" if expect_pass else "fail", "observed": "pass" if r.ok() else "fail",
                  "as_expected": ok, "failures": r.failures[:3], "decision_changes": r.decision_changes[:3],
                  "nonzero_diffs": len(r.diffs), "max_abs": r.max_abs})


c0 = stats["contrasts_5_9_R4P"][1]
case("identical JSON", B(stats), B(stats), True)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["mean"] += 1.21e-10
case("float noise 1.21e-10 (observed cross-environment)", B(stats), B(s), True)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["two_level_boot_ci95"][0] += 5e-9
case("float noise 5e-9 in an interval bound", B(stats), B(s), True)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["mean"] += 1e-3
case("material float change 1e-3", B(stats), B(s), False)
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
case("integer count changed", B(stats), B(s), False)
s = copy.deepcopy(stats); s["contrasts_5_9_R4P"][1]["a"] = "F/dense/w8a8"
case("identifier changed", B(stats), B(s), False)
rows = pc.splitlines(keepends=True)
case("CSV identical", pc.encode(), pc.encode(), True, "x.csv")
case("CSV row removed", pc.encode(), "".join(rows[:-1]).encode(), False, "x.csv")
case("CSV row added", pc.encode(), (pc + rows[-1]).encode(), False, "x.csv")
hdr = rows[0].rstrip("\n").split(",")
i = hdr.index("restricted_fmax")
r1 = rows[1].rstrip("\n").split(",")
r1n = list(r1); r1n[i] = repr(float(r1[i]) + 1e-12)
case("CSV float noise 1e-12", pc.encode(), "".join([rows[0], ",".join(r1n) + "\n"] + rows[2:]).encode(), True, "x.csv")
r1n = list(r1); r1n[i] = repr(float(r1[i]) + 0.5)
case("CSV float change 0.5 MHz", pc.encode(), "".join([rows[0], ",".join(r1n) + "\n"] + rows[2:]).encode(), False, "x.csv")
j = hdr.index("fitter_m20k")
r1n = list(r1); r1n[j] = str(int(r1[j]) + 1)
case("CSV integer M20K changed", pc.encode(), "".join([rows[0], ",".join(r1n) + "\n"] + rows[2:]).encode(), False, "x.csv")
case("Markdown identical", md.encode(), md.encode(), True, "x.md")
case("Markdown number changed by 2 units", md.encode(), md.replace("2.263", "2.265", 1).encode(), False, "x.md")
case("Markdown text changed", md.encode(), md.replace("bernoulli", "bernoully", 1).encode(), False, "x.md")
ok = all(c["as_expected"] for c in cases)
print(json.dumps({"all_as_expected": ok, "cases": cases}, indent=1))
sys.exit(0 if ok else 1)
