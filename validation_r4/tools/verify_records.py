"""
Recompute the headline values of the R4 validation from the compact records in validation_r4/records/ and compare them
with validation_r4/records/expected_headline.json (values computed independently from the complete private records)
using compare_outputs.py (exact for structure, counts and decisions; floats within abs 1e-8 + rel 1e-9).

  python validation_r4/tools/verify_records.py [--out work/verify_records.json]
Needs numpy-free Python 3.10+ and scipy (Clopper-Pearson interval). Exit 0 if every value agrees.
Sign convention: error = predicted - measured; under-prediction means predicted < measured.
"""
import argparse
import csv
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE.parent / "records"
sys.path.insert(0, str(HERE))
import compare_outputs as CO  # noqa: E402
from scipy.stats import beta  # noqa: E402


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [lo, hi]


def rd(p):
    return list(csv.DictReader(open(p)))


def merr(rows):
    e = [int(r["pred_point"]) - int(r["fitter_m20k"]) for r in rows]
    n = len(e)
    ex = sum(x == 0 for x in e)
    return {"n": n, "exact": ex, "under": sum(x < 0 for x in e), "over": sum(x > 0 for x in e),
            "mae": sum(abs(x) for x in e) / n, "rmse": math.sqrt(sum(x * x for x in e) / n), "max_abs": max(abs(x) for x in e),
            "error_distribution": {str(k): v for k, v in sorted(Counter(e).items())}, "exact_rate": ex / n,
            "exact_rate_cp95": cp(ex, n)}


def compute():
    V = {}
    pc = rd(REC / "memory/per_compile.csv")
    s1 = [r for r in pc if r["seed"] == "1"]
    fits1 = [r for r in s1 if r["status"] == "fit"]
    e1 = [r for r in s1 if r["set"] == "e1"]
    V["memory_E1"] = merr([r for r in e1 if r["status"] == "fit"])
    V["memory_E1"].update(reached_fitter=len(e1), fit=sum(r["status"] == "fit" for r in e1),
                          feasibility_correct=sum((r["pred_feasible"] == "True") == (r["status"] == "fit") for r in e1))
    V["memory_all_seed1"] = merr(fits1)
    V["memory_all_seed1"]["distinct_configurations_compiled"] = len(s1)
    V["compile_runs"] = {"total": len(pc), "seed1": len(s1), "extra_seeds": len(pc) - len(s1),
                         "status": dict(Counter(r["status"] for r in pc))}
    fits = [r for r in pc if r["status"] == "fit"]
    fm = [float(r["restricted_fmax"]) for r in fits]
    V["fmax"] = {"min": min(fm), "max": max(fm), "n_fits": len(fits), "signoff_ok": sum(r["signoff_ok"] == "True" for r in fits)}
    pa = rd(REC / "memory/per_array.csv")
    V["upper_estimate"] = {"m20k_placed_instances_all_seeds": sum(r["pred_place"] == "M20K" for r in pa),
                           "m20k_placed_instances_seed1": sum(r["pred_place"] == "M20K" and r["seed"] == "1" for r in pa),
                           "violations": sum(r["upper_violation"] == "True" for r in pa)}
    runs = rd(REC / "cycles/runs.csv")
    V["frames"] = {"frames": len(runs), "bit_exact": sum(r["pass"] == "True" for r in runs),
                   "runs": len({(r["case"], r["run"]) for r in runs}), "packs": len({r["case"] for r in runs}),
                   "buffer_violations": sum(int(r["buffer_violations"] or 0) for r in runs),
                   "n_tiles_distinct": sorted({int(r["n_tiles"]) for r in runs}), "n_tiles_max": max(int(r["n_tiles"]) for r in runs)}
    idle = [r for r in runs if r["run"] == "clean" and r["post_restart"] == "False"]
    post = [r for r in runs if r["post_restart"] == "True"]
    V["idle_start"] = {"n": len(idle), "exact": sum(float(r["err"]) == 0 for r in idle)}
    V["post_restart"] = {"n": len(post), "exact": sum(float(r["err"]) == 0 for r in post),
                         "longer": sum(float(r["err"]) < 0 for r in post), "max_excess_rel": max(-float(r["rel"]) for r in post)}
    e2 = [r for r in runs if r["run"].startswith("e2_")]
    V["e2_classes"] = {}
    for c in sorted({r["class"] for r in e2}):
        rel = [float(r["rel"]) for r in e2 if r["class"] == c]
        V["e2_classes"][c] = {"n": len(rel), "over": sum(x > 0 for x in rel), "under": sum(x < 0 for x in rel),
                              "exact": sum(x == 0 for x in rel), "max_abs_rel": max(abs(x) for x in rel),
                              "max_over_rel": max([x for x in rel if x > 0], default=0.0),
                              "max_under_rel": min([x for x in rel if x < 0], default=0.0)}
    e3c = {r["case"]: r for r in runs if r["set"] == "e3" and r["run"] == "clean" and r["post_restart"] == "False" and r["image"] == "1"}
    V["ablation_DE"] = {}
    for w in sorted({c.rsplit("_", 1)[0] for c in e3c}):
        d, e = e3c.get(w + "_D"), e3c.get(w + "_E")
        if d and e:
            V["ablation_DE"][w] = {"ratio_meas": float(d["meas"]) / float(e["meas"]), "ratio_pred": float(d["pred"]) / float(e["pred"]),
                                   "D_minus_E": int(float(d["meas"]) - float(e["meas"])), "overlap_E": int(float(e["overlap"]))}
    te = json.loads((REC / "e4/tile_enum.json").read_text())
    V["tiles"] = {"points": len(te["rows"]), "refused": sum("error" in r for r in te["rows"]),
                  "packed": sum("error" not in r for r in te["rows"]),
                  "workloads": {Path(ex).name: {"feasible": a["n_feasible"], "packed": a["n_points"], "pareto": len(a["pareto"]),
                                                "tf8_on_pareto": ["tile", 8, 2] in [list(p) for p in a["pareto"]]}
                                for ex, a in te["analysis"].items()}}
    s = json.loads((REC / "ml/stats_r4.json").read_text())
    V["ml_contrasts_5_9"] = [{k: c[k] for k in ("a", "b", "mean", "established")} for c in s["contrasts_5_9_R4P"]]
    V["ml_established_any"] = any(c["established"] for c in s["contrasts_5_9_R4P"]) or \
        any(c.get("established") for c in s["contrasts_10_12_POST"])
    cl = json.loads((REC / "ml/classical.json").read_text())
    V["classical_oa"] = {k: v["oa"] for k, v in cl["models"].items()}
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/verify_records.json")
    a = ap.parse_args()
    got = compute()
    exp_bytes = (REC / "expected_headline.json").read_bytes()
    got_bytes = json.dumps(got, indent=1).encode()
    rep = CO.compare_file("headline.json", exp_bytes, got_bytes)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"pass": rep.ok(), "report": rep.as_dict(), "values": got}, indent=1))
    print(json.dumps({"pass": rep.ok(), "failures": rep.failures[:20], "decision_changes": rep.decision_changes,
                      "nonzero_numeric_diffs": len(rep.diffs), "max_abs_diff": rep.max_abs}, indent=1))
    sys.exit(0 if rep.ok() else 1)


if __name__ == "__main__":
    main()
