"""
R4 E1 / E11 evaluation (registered before any R4 compile; protocol 03 sections E1, E11).

Inputs: results/predictions/{e1,e3,e4v,e5}.json (frozen predictions), results/quartus_r4.json (fitter results),
quartus/<set>/<case>/seed<k>/layer.fit.rpt (per-array placement, frozen parser fitrpt.py).
Outputs: results/memory/{per_compile.csv, per_array.csv, memory_eval.json}.
Readings (E1, seed-1 compiles of the E1 set): SUPPORTED / PARTIALLY SUPPORTED / NOT SUPPORTED exactly as registered.
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R4 = HERE.parent
sys.path.insert(0, str(HERE / "frozen_models"))
import fitrpt  # noqa: E402

SETS = ("e1", "e3", "e4v", "e5")
M20K_TOTAL = 353


def r2_name(full):  # identical to 14_.../08_R2_Analysis/scripts/r2_memory_model.py r2_name
    last = full.split("|")[-1]
    m = re.match(r"g_region\[(\d)\]\.(?:g_bank1\.)?mem(\d)$", last)
    return f"region{m.group(1)}.mem{m.group(2)}" if m else last


def fail_class(row):
    if not row.get("error"):
        return "fit"
    det = (row.get("error_detail") or "") + " " + row.get("error", "")
    if row["error"] == "quartus_fit failed" and re.search(r"RAM|M20K|memory|resources|fit", det, re.I):
        return "fitter-infeasible"
    return "tool-failure"


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [float(lo), float(hi)]


def stats(rows):
    ok = [r for r in rows if r["status"] == "fit"]
    e = [r["error"] for r in ok]
    n = len(ok)
    if not n:
        return {"n_fit": 0}
    exact = sum(1 for x in e if x == 0)
    return {"n_fit": n, "mae": sum(abs(x) for x in e) / n, "rmse": math.sqrt(sum(x * x for x in e) / n),
            "max_abs": max(abs(x) for x in e), "bias": sum(e) / n, "exact": exact, "exact_rate": exact / n,
            "exact_rate_ci95": clopper_pearson(exact, n), "under": sum(1 for x in e if x < 0),
            "over": sum(1 for x in e if x > 0), "under_cases": [(r["case"], r["error"]) for r in ok if r["error"] < 0],
            "upper_violations_total": sum(1 for r in ok if r["fitter_m20k"] > r["pred_upper"])}


def main():
    preds = {}
    for s in SETS:
        p = R4 / "results/predictions" / f"{s}.json"
        if p.exists():
            for r in json.loads(p.read_text())["records"]:
                preds[(s, r["id"])] = r
    qrows = json.loads((R4 / "results/quartus_r4.json").read_text()) if (R4 / "results/quartus_r4.json").exists() else []
    out_dir = R4 / "results/memory"
    out_dir.mkdir(parents=True, exist_ok=True)
    comp, arrays = [], []
    for q in qrows:
        key = (q["qtag"], q["case"])
        if key not in preds:
            continue
        pr = preds[key]["prediction"]
        m = pr["memory"]
        st = fail_class(q)
        row = {"set": q["qtag"], "case": q["case"], "seed": q["seed"], "status": st, "pred_point": m["m20k_point"],
               "pred_upper": m["m20k_upper"], "pred_feasible": m["feasible_pred"],
               "fitter_m20k": q.get("m20ks"), "error": (m["m20k_point"] - q["m20ks"]) if st == "fit" else None,
               "alms": q.get("alms"), "dsps": q.get("dsps"), "restricted_fmax": q.get("restricted_fmax_mhz"),
               "reportable_fmax": q.get("reportable_fmax_mhz"), "timing_limit": q.get("timing_limit"),
               "signoff_ok": q.get("signoff_ok"), "fail_detail": (q.get("error") or "") + " " + (q.get("error_detail") or ""),
               "n_tiles": pr["n_tiles"], "input_shape": "x".join(map(str, pr["input_shape"])), "mode": pr["stem_mode"],
               "tf": pr["tf"], "buffers": pr["buffers"], "compile_sec": q.get("compile_sec")}
        comp.append(row)
        rpt = R4 / "quartus" / q["qtag"] / q["case"] / f"seed{q['seed']}" / "layer.fit.rpt"
        if st == "fit" and rpt.exists():
            rams, nphys = fitrpt.ram_inventory(rpt)
            meas = {}
            for r in rams:
                n = r2_name(r["name"])
                meas.setdefault(n, {"type": r["type"], "blocks": 0, "depth": r["depth"], "width": r["width"]})
                meas[n]["blocks"] += r["blocks"]
            row["fitter_phys_m20k"] = nphys
            seen = set()
            for a in m["arrays"]:
                f = meas.get(a["name"])
                seen.add(a["name"])
                fb = f["blocks"] if f and f["type"] == "M20K" else 0
                ftype = f["type"] if f else "logic/absent"
                arrays.append({"set": q["qtag"], "case": q["case"], "seed": q["seed"], "array": a["name"], "unit": a["unit"],
                               "depth": a["depth"], "width": a["width"], "cls": a["cls"], "pred_place": a["pred_place"],
                               "pred_blocks": a["b_slice"], "b_max": H_bmax(a), "fitter_type": ftype, "fitter_blocks": fb,
                               "place_match": (a["pred_place"] == "M20K") == (ftype == "M20K"),
                               "upper_violation": fb > H_bmax(a), "rom_margin": a["rom_margin"]})
            for n, f in meas.items():
                if n not in seen:
                    arrays.append({"set": q["qtag"], "case": q["case"], "seed": q["seed"], "array": n, "unit": "?",
                                   "depth": f["depth"], "width": f["width"], "cls": "unlisted", "pred_place": "absent",
                                   "pred_blocks": 0, "b_max": 0, "fitter_type": f["type"],
                                   "fitter_blocks": f["blocks"] if f["type"] == "M20K" else 0, "place_match": False,
                                   "upper_violation": f["type"] == "M20K" and f["blocks"] > 0, "rom_margin": None})
    for name, rows in (("per_compile.csv", comp), ("per_array.csv", arrays)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(out_dir / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, keys)
                w.writeheader()
                w.writerows(rows)
    res = {}
    for s in SETS:
        s1 = [r for r in comp if r["set"] == s and r["seed"] == 1]
        res[s] = {"seed1": stats(s1), "n_compiles": len([r for r in comp if r["set"] == s]),
                  "status_counts": {k: sum(1 for r in s1 if r["status"] == k) for k in ("fit", "fitter-infeasible", "tool-failure")},
                  "feasibility_misclassified": [(r["case"], r["pred_point"], r["status"]) for r in s1 if
                                                (r["status"] == "fit") != r["pred_feasible"] and r["status"] != "tool-failure"]}
    e1 = res.get("e1", {}).get("seed1", {})
    if e1.get("n_fit"):
        mis = res["e1"]["feasibility_misclassified"]
        a, b, c, d = e1["under"] == 0, e1["mae"] <= 1.0, e1["exact_rate"] >= 0.80, not mis
        partial = (e1["under"] <= 1 and all(abs(x) <= 2 for _, x in e1["under_cases"]) and e1["mae"] <= 3 and d)
        res["e1_verdict"] = {"a_no_under": a, "b_mae_le_1": b, "c_exact_ge_80pct": c, "d_no_feasibility_error": d,
                             "verdict": "SUPPORTED" if (a and b and c and d) else "PARTIALLY SUPPORTED" if partial else "NOT SUPPORTED"}
    arr_fit = [x for x in arrays if x["pred_place"] == "M20K"]
    res["e11"] = {"arrays_pred_m20k": len(arr_fit), "upper_violations": [x for x in arrays if x["upper_violation"]],
                  "placement_mismatches": [x for x in arrays if not x["place_match"]][:200],
                  "n_placement_mismatches": sum(1 for x in arrays if not x["place_match"])}
    seeds = {}
    for r in comp:
        seeds.setdefault((r["set"], r["case"]), {})[r["seed"]] = (r["fitter_m20k"], r["alms"], r["reportable_fmax"], r["status"])
    res["seed_sensitivity"] = {f"{k[0]}/{k[1]}": v for k, v in seeds.items() if len(v) > 1}
    (out_dir / "memory_eval.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: (v if k != "e11" else {kk: vv for kk, vv in v.items() if kk != "placement_mismatches"})
                      for k, v in res.items()}, indent=1, default=str)[:5000])


def H_bmax(a):
    import hw_cost_model_r2 as H
    return H.b_max(a["depth"], a["width"])


if __name__ == "__main__":
    main()
