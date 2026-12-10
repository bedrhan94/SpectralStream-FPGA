"""
Near-capacity evaluation under the registration (1e05a73d) as amended by NC-1 (decision rule) and NC-2 (tool paths).
Classification is made from the RAW evidence of each configuration, in this order:
  prediction gate / packing (results/nc_gate.json)       -> packer_refusal | prediction_gate_failure
  clean RTL run (sims/<set>/<id>/summary.json)            -> rtl_failure (missing record: tool_failure)
  compile (quartus/nc/<id>/seed1/: layer.fit.summary, layer.fit.rpt, compile.log)
      'Fitter Status : Successful'                        -> fit (M20K = Total RAM Blocks; per-array placement with the
                                                             frozen fitrpt.py, names / b_max as the frozen eval_memory.py)
      'requires N M20K RAM blocks, but the selected device can contain only M M20K RAM blocks'
                                                          -> memory_infeasible (N recorded)
      other quartus_fit error                             -> other_fitter_failure (quoted verbatim)
      quartus_syn / wrapper / missing reports             -> tool_failure
Conclusion: NOT SUPPORTED if any of C1-C3 is violated; SUPPORTED if all eight are interpretable and none is violated;
INCONCLUSIVE otherwise. Sign: error = predicted point - measured.

  r4x py near_capacity/nc_tools/nc_eval.py
-> NEAR_CAPACITY_RESULTS.csv, NEAR_CAPACITY_PER_ARRAY_CHECK.csv, NEAR_CAPACITY_FEASIBILITY_MATRIX.json (top level),
   near_capacity/results/nc_eval.json
"""
import csv
import json
import re
import sys
from pathlib import Path

NC = Path(__file__).resolve().parents[1]
H = NC.parent
sys.path[:0] = [str(NC / "code"), str(NC / "code/frozen_models")]
import fitrpt  # noqa: E402  (frozen parser)
from eval_memory import H_bmax, r2_name  # noqa: E402  (frozen R4 evaluation helpers)

REG = json.loads((NC / "protocol/NEAR_CAPACITY_PREREGISTRATION.json").read_text())
TOTAL = REG["device"]["m20k_total"]
MEM_RE = re.compile(r"requires (\d+) M20K RAM blocks, but the selected device can contain only (\d+) M20K RAM blocks")
INTERPRETABLE = ("fit", "memory_infeasible")


def preds():
    out = {}
    for s in ("nc", "nc_retry"):
        f = NC / "results/predictions" / f"{s}.json"
        if f.exists():
            for r in json.loads(f.read_text())["records"]:
                out[r["id"]] = r
    return out


def qrows():
    f = NC / "results/quartus_r4.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    return {r["case"]: r for r in rows if r["qtag"] == "nc" and r["seed"] == 1}


def classify(cid, c, gate, pr, q):
    e = {"id": cid, "outcome": None, "detail": ""}
    g = gate.get(cid, {})
    if not g.get("packed"):
        e.update(outcome="packer_refusal", detail=str(g.get("packer_error")))
        return e
    if not g.get("gate_pass"):
        e.update(outcome="prediction_gate_failure",
                 detail=f"recomputed {g.get('recomputed_point')}/{g.get('recomputed_upper')} vs registered "
                        f"{c['m20k_point']}/{c['m20k_upper']}")
        return e
    pset = g.get("pack_set", "nc")
    summ = NC / "sims" / pset / cid / "summary.json"
    if not summ.exists():
        e.update(outcome="tool_failure", detail="no clean RTL record")
        return e
    s = json.loads(summ.read_text())
    e["rtl_pass"], e["rtl_cycles"] = s.get("pass"), s.get("cycles")
    if not s.get("pass"):
        e.update(outcome="rtl_failure", detail="clean RTL run failed")
        return e
    d = NC / "quartus/nc" / cid / "seed1"
    fsum, frpt, clog = d / "layer.fit.summary", d / "layer.fit.rpt", d / "compile.log"
    txt = ""
    for p in (frpt, clog):
        if p.exists():
            txt += p.read_text(errors="replace") + "\n"
    m = MEM_RE.search(txt)
    if fsum.exists() and re.search(r"Fitter Status : Successful", fsum.read_text()):
        t = fsum.read_text()
        rb = re.search(r"Total RAM Blocks : ([\d,]+) / (\d+)", t)
        e.update(outcome="fit", measured_m20k=int(rb.group(1).replace(",", "")))
        al = re.search(r"Logic utilization \(in ALMs\) : ([\d,]+)", t)
        e["alms"] = int(al.group(1).replace(",", "")) if al else None
        e["fit_summary_sha256"] = __import__("hashlib").sha256(fsum.read_bytes()).hexdigest()
        if q:
            e.update(restricted_fmax_mhz=q.get("restricted_fmax_mhz"), reportable_fmax_mhz=q.get("reportable_fmax_mhz"),
                     timing_limit=q.get("timing_limit"), dsps=q.get("dsps"), registers=q.get("registers"),
                     json_m20ks=q.get("m20ks"), compile_sec=q.get("compile_sec"))
        return e
    if m:
        e.update(outcome="memory_infeasible", required_m20k=int(m.group(1)), device_m20k=int(m.group(2)),
                 detail=m.group(0), compile_sec=(q or {}).get("compile_sec"))
        return e
    fit_err = re.findall(r"Error \(\d+\): [^\n]*", frpt.read_text(errors="replace")) if frpt.exists() else []
    if q and q.get("error") == "quartus_fit failed":
        e.update(outcome="other_fitter_failure", detail=" | ".join(fit_err[:5]) or q.get("error_detail", ""),
                 compile_sec=q.get("compile_sec"))
        return e
    e.update(outcome="tool_failure", detail=(q or {}).get("error", "no compile record") + " " +
             " | ".join(re.findall(r"Error[^\n]*", clog.read_text(errors="replace"))[:5] if clog.exists() else []),
             compile_sec=(q or {}).get("compile_sec"))
    return e


def per_array(cid, pr, d):
    rams, nphys = fitrpt.ram_inventory(d / "layer.fit.rpt")
    meas = {}
    for r in rams:
        n = r2_name(r["name"])
        meas.setdefault(n, {"type": r["type"], "blocks": 0, "depth": r["depth"], "width": r["width"]})
        meas[n]["blocks"] += r["blocks"]
    rows, seen = [], set()
    for a in pr["prediction"]["memory"]["arrays"]:
        f = meas.get(a["name"])
        seen.add(a["name"])
        fb = f["blocks"] if f and f["type"] == "M20K" else 0
        ftype = f["type"] if f else "logic/absent"
        bmax = H_bmax(a)
        rows.append({"id": cid, "array": a["name"], "unit": a["unit"], "depth": a["depth"], "width": a["width"],
                     "cls": a["cls"], "pred_place": a["pred_place"], "pred_blocks_point": a["b_slice"],
                     "b_max_conditional_upper": bmax, "fitter_type": ftype, "fitter_blocks": fb,
                     "place_match": (a["pred_place"] == "M20K") == (ftype == "M20K"),
                     "point_error": a["b_slice"] - fb, "upper_violation": fb > bmax})
    for n, f in meas.items():
        if n not in seen:
            rows.append({"id": cid, "array": n, "unit": "?", "depth": f["depth"], "width": f["width"], "cls": "unlisted",
                         "pred_place": "absent", "pred_blocks_point": 0, "b_max_conditional_upper": 0,
                         "fitter_type": f["type"], "fitter_blocks": f["blocks"] if f["type"] == "M20K" else 0,
                         "place_match": False, "point_error": -(f["blocks"] if f["type"] == "M20K" else 0),
                         "upper_violation": f["type"] == "M20K" and f["blocks"] > 0})
    return rows, nphys


def main():
    gate = json.loads((NC / "results/nc_gate.json").read_text())
    P, Q = preds(), qrows()
    res, arrays = [], []
    for c in REG["configurations"]:
        cid = c["id"]
        e = classify(cid, c, gate, P.get(cid), Q.get(cid))
        e.update(workload=c["export"], stem_mode=c["stem_mode"], tf=c["tf"], buffers=c["buffers"], n_tiles=c["n_tiles"],
                 pred_point=c["m20k_point"], pred_upper_total=c["m20k_upper"], pred_feasible=c["predicted_feasible"],
                 pred_margin=TOTAL - c["m20k_point"], pack_set=gate.get(cid, {}).get("pack_set"))
        meas = e.get("measured_m20k") if e["outcome"] == "fit" else e.get("required_m20k")
        e["measured_or_required_m20k"] = meas
        if meas is not None:
            e["signed_error"] = c["m20k_point"] - meas
            e["abs_error"] = abs(e["signed_error"])
            e["actual_margin"] = TOTAL - meas
        e["interpretable"] = e["outcome"] in INTERPRETABLE and meas is not None
        if e["outcome"] == "fit":
            rows, nphys = per_array(cid, P[cid], NC / "quartus/nc" / cid / "seed1")
            arrays += rows
            e["fitter_phys_m20k"] = nphys
            e["per_array_upper_violations"] = sum(1 for r in rows if r["upper_violation"])
            e["per_array_placement_mismatches"] = sum(1 for r in rows if not r["place_match"])
            e["conservative_misclassification"] = not c["predicted_feasible"]
        # criteria
        e["C1_violation"] = c["predicted_feasible"] and e["outcome"] == "memory_infeasible"
        e["C2_violation"] = meas is not None and e["outcome"] in INTERPRETABLE and meas > c["m20k_point"]
        e["C3_violation"] = e.get("per_array_upper_violations", 0) > 0
        res.append(e)
    viol = [e["id"] for e in res if e["C1_violation"] or e["C2_violation"] or e["C3_violation"]]
    nonint = [e["id"] for e in res if not e["interpretable"]]
    concl = "NOT SUPPORTED" if viol else ("SUPPORTED" if not nonint else "INCONCLUSIVE")
    ev = [e for e in res if e["interpretable"]]
    fits = [e for e in ev if e["outcome"] == "fit"]
    errs = [e["signed_error"] for e in ev]
    ferrs = [e["signed_error"] for e in fits]
    cm = {"predicted_feasible": {"fit": 0, "memory_infeasible": 0}, "predicted_infeasible": {"fit": 0, "memory_infeasible": 0}}
    for e in ev:
        cm["predicted_feasible" if e["pred_feasible"] else "predicted_infeasible"][e["outcome"]] += 1
    summary = {
        "conclusion": concl, "rule": "amendment NC-1 (frozen 2026-12-09T23:11:36Z)",
        "violations": viol, "not_interpretable": {e["id"]: e["outcome"] for e in res if not e["interpretable"]},
        "n_configurations": len(res), "n_interpretable": len(ev), "n_fit": len(fits),
        "n_memory_infeasible": sum(1 for e in ev if e["outcome"] == "memory_infeasible"),
        "count_evidence": {"n": len(errs), "exact": sum(1 for x in errs if x == 0),
                           "mae": (sum(abs(x) for x in errs) / len(errs)) if errs else None,
                           "max_over_prediction": max([x for x in errs if x > 0], default=0),
                           "max_under_prediction": -min([x for x in errs if x < 0], default=0),
                           "signed_errors": {e["id"]: e["signed_error"] for e in ev}},
        "fits_only": {"n": len(ferrs), "exact": sum(1 for x in ferrs if x == 0),
                      "mae": (sum(abs(x) for x in ferrs) / len(ferrs)) if ferrs else None},
        "feasibility_confusion": cm,
        "feasibility_correct": sum(1 for e in ev if (e["outcome"] == "fit") == e["pred_feasible"]),
        "conservative_misclassifications": [e["id"] for e in ev if e["outcome"] == "fit" and not e["pred_feasible"]],
        "unsafe_misclassifications": [e["id"] for e in ev if e["outcome"] == "memory_infeasible" and e["pred_feasible"]],
        "per_array": {"arrays_checked": len(arrays), "upper_violations": sum(1 for a in arrays if a["upper_violation"]),
                      "placement_mismatches": sum(1 for a in arrays if not a["place_match"])},
    }
    (NC / "results/nc_eval.json").write_text(json.dumps({"summary": summary, "configurations": res}, indent=1, default=str))
    cols = ["id", "workload", "stem_mode", "tf", "buffers", "n_tiles", "pack_set", "pred_point", "pred_upper_total",
            "pred_feasible", "pred_margin", "outcome", "measured_or_required_m20k", "signed_error", "abs_error",
            "actual_margin", "interpretable", "C1_violation", "C2_violation", "C3_violation", "per_array_upper_violations",
            "per_array_placement_mismatches", "conservative_misclassification", "restricted_fmax_mhz", "reportable_fmax_mhz",
            "timing_limit", "alms", "dsps", "registers", "compile_sec", "rtl_pass", "rtl_cycles", "detail"]
    with open(H / "NEAR_CAPACITY_RESULTS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for e in res:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in e.items()})
    if arrays:
        with open(H / "NEAR_CAPACITY_PER_ARRAY_CHECK.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(arrays[0]))
            w.writeheader()
            w.writerows(arrays)
    (H / "NEAR_CAPACITY_FEASIBILITY_MATRIX.json").write_text(json.dumps({
        "device_m20k": TOTAL, "predicted_feasible_rule": "point prediction <= 353",
        "matrix_over_interpretable_outcomes": cm, "interpretable": [e["id"] for e in ev],
        "excluded_not_interpretable": summary["not_interpretable"],
        "feasibility_correct": summary["feasibility_correct"], "n_interpretable": len(ev),
        "conservative_misclassifications": summary["conservative_misclassifications"],
        "unsafe_misclassifications": summary["unsafe_misclassifications"],
        "per_configuration": {e["id"]: {"pred_point": e["pred_point"], "pred_feasible": e["pred_feasible"],
                                        "outcome": e["outcome"], "measured_or_required": e.get("measured_or_required_m20k")}
                              for e in res}}, indent=1))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
