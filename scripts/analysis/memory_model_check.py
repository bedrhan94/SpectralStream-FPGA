"""
Check of the block-memory model (spectral/hw_memory_model.py) against the recorded compilations. Read-only on the
records; no synthesis or simulation.

Inputs (work tree $SATX_V3_ROOT, written by rtl/m4g_r1/quartus_m4.py, rtl/m4g_r1/run_m4.py and the board build):
  06_Results/raw/quartus_m4.json                         core-only compilations (results/hardware/quartus_m4_compiles.json)
  03_RTL/quartus/m4/<qtag>/<case>/seed<s>/layer.fit.rpt  fitter RAM summary and physical RAM placement of each
  03_RTL/sim/m4/<qtag>/<case>/m4.json                    pack parameters
  11_Board_Validation/packs/<name>/m4.json, 11_Board_Validation/quartus/<name>/r1_*_s1/*.fit.rpt   board designs
  06_Results/statistics/hw_model_validation.json         fitted MLAB threshold of the earlier model
  06_Results/statistics/hyrank_hw.json                   labels of the HyRANK packs
Output: $SS_ANALYSIS_OUT (default $SATX_V3_ROOT/06_Results/analysis)/memory_model.{json,md}. Recorded output:
results/analysis/memory_model.{json,md}.

The one parameter of the model (ROM_DEPTH_MIN) is chosen on the 309 non-HyRANK compilations; the 54 HyRANK
compilations (18 packs x 3 fitter seeds) and the 7 board designs are held out. In the output, r1_* (R1) is the earlier
cost model, spectral/hw_cost_model.py (r1_1280 with its default MLAB threshold, r1_fit with the fitted one), and r2_*
(R2) is spectral/hw_memory_model.py (r2_point, and r2_upper, the packing-independent upper estimate).
Run: source env.sh v3; python scripts/analysis/memory_model_check.py
"""
import json
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SS = Path(os.environ["SS_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])  # work tree with the compile and simulation records
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SS / "spectral"))
import fitrpt  # noqa: E402
import hw_memory_model as M  # noqa: E402
import hw_cost_model as H1  # noqa: E402  (earlier model, for the equivalence check)

OUT = Path(os.environ.get("SS_ANALYSIS_OUT") or V3 / "06_Results/analysis")
BUDGET = 353


def r2_name(full):
    last = full.split("|")[-1]
    m = re.match(r"g_region\[(\d)\]\.(?:g_bank1\.)?mem(\d)$", last)
    return f"region{m.group(1)}.mem{m.group(2)}" if m else last


def measured(rpt, prefix=None):
    rams, nphys = fitrpt.ram_inventory(rpt)
    if prefix:
        rams = [r for r in rams if prefix in r["name"]]
    per = {}
    other = []
    for r in rams:
        n = r2_name(r["name"])
        if r["type"] == "M20K":
            per[n] = per.get(n, 0) + r["blocks"]
        else:
            other.append((n, r["type"]))
    return per, other, nphys


def stats(rows, key_pred, key_meas="m20k"):
    e = [r[key_pred] - r[key_meas] for r in rows]
    if not e:
        return None
    return {"n": len(e), "mae": st.mean(abs(x) for x in e), "bias": st.mean(e), "max_abs": max(abs(x) for x in e),
            "mape_pct": 100 * st.mean(abs(r[key_pred] - r[key_meas]) / r[key_meas] for r in rows),
            "under": sum(x < 0 for x in e), "equal": sum(x == 0 for x in e), "over": sum(x > 0 for x in e),
            "worst_under": min(e), "worst_over": max(e)}


def main():
    mlab_fit = M.legacy_mlab_bits(V3)
    recs = []
    for r in json.loads((V3 / "06_Results/raw/quartus_m4.json").read_text()):
        if r.get("error"):
            continue
        p = json.loads((V3 / "03_RTL/sim/m4" / r["qtag"] / r["case"] / "m4.json").read_text())["params"]
        rpt = V3 / "03_RTL/quartus/m4" / r["qtag"] / r["case"] / f"seed{r['seed']}" / "layer.fit.rpt"
        per, other, nphys = measured(rpt)
        assert nphys == r["m20ks"], (r["case"], nphys, r["m20ks"])
        recs.append({"set": "val_hyrank" if r["qtag"] == "m4g_hyr" else "cal", "qtag": r["qtag"], "case": r["case"],
                     "seed": r["seed"], "params": p, "m20k": r["m20ks"], "per": per, "other": other})
    cal = [x for x in recs if x["set"] == "cal"]
    val = [x for x in recs if x["set"] != "cal"]

    # R1 model equivalence (the reproduced legacy model equals spectral/hw_cost_model.py)
    for mb in (1280, mlab_fit):
        H1.MLAB_BITS = mb
        for x in recs:
            assert M.legacy_m20k(x["params"], mb) == H1.m20k(H1.memories(x["params"], "m4")), x["case"]

    # ---- 1. storage class of every array, as placed by the fitter
    placement = defaultdict(Counter)
    for x in recs:
        inv = {n: (u, n, d, w, c) for (u, n, d, w, c) in M.inventory(x["params"])}
        for n, mem in inv.items():
            placement[(mem[0], re.sub(r"\d", "#", n) if n.startswith("region") else n, mem[4])][
                "M20K" if n in x["per"] else "not M20K"] += 1
        for n in x["per"]:
            assert n in inv, ("unlisted M20K array", x["case"], n)
        for n, t in x["other"]:
            placement[("core", re.sub(r"\[\d+\]", "", n), "pipeline")][t] += 1

    # ---- 2. the one parameter: ROM depth threshold, chosen on the calibration set
    def map_errors(rows, dmin):
        err = 0
        for x in rows:
            for mem in M.inventory(x["params"]):
                err += (M.mapped(mem, dmin) == "M20K") != (mem[1] in x["per"])
        return err

    cand = [8, 16, 32, 64, 128, 256, 512]
    thr = {d: {"cal_mapping_errors": map_errors(cal, d), "val_mapping_errors": map_errors(val, d)} for d in cand}
    best = min(cand, key=lambda d: (thr[d]["cal_mapping_errors"], -d))
    assert best == M.ROM_DEPTH_MIN, (best, thr)
    rom_cases = defaultdict(lambda: {"M20K": [], "logic": []})
    for x in recs:
        for (u, n, d, w, c) in M.inventory(x["params"]):
            if c == "ROM":
                rom_cases[n]["M20K" if n in x["per"] else "logic"].append(d)
    rom_depths = {n: {k: [min(v), max(v), len(v)] if v else None for k, v in z.items()} for n, z in rom_cases.items()}
    map_exceptions = []
    for x in recs:
        for mem in M.inventory(x["params"]):
            if (M.mapped(mem) == "M20K") != (mem[1] in x["per"]):
                map_exceptions.append({"set": x["set"], "case": x["case"], "seed": x["seed"], "array": mem[1],
                                       "depth": mem[2], "width": mem[3], "measured_m20k_total": x["m20k"]})

    # ---- 3. predictions per record
    for x in recs:
        p = x["params"]
        x["r1_1280"] = M.legacy_m20k(p, 1280)
        x["r1_fit"] = M.legacy_m20k(p, mlab_fit)
        x["r2_point"] = M.m20k_point(p)
        x["r2_upper"] = M.m20k_upper(p)
        x["r2_upper_allrom"] = M.m20k_upper(p, all_roms=True)
        x["ideal_blocks"] = -(-M.ideal_bits(p) // M.B_BITS)

    # per-array block count: b_min / b_max against the fitter
    per_array = defaultdict(lambda: Counter())
    for x in recs:
        for (u, n, d, w, c) in M.inventory(x["params"]):
            if n in x["per"]:
                k = re.sub(r"\d", "#", n) if n.startswith("region") else n
                b = x["per"][n]
                per_array[k]["n"] += 1
                per_array[k]["eq_bmin"] += b == M.b_min(d, w)
                per_array[k]["above_bmin"] += b > M.b_min(d, w)
                per_array[k]["below_bmin"] += b < M.b_min(d, w)
                per_array[k]["above_bmax"] += b > M.b_max(d, w)
                per_array[k]["eq_bslice"] += b == M.b_slice(d, w)
                per_array[k]["above_bslice"] += b > M.b_slice(d, w)
                per_array[k]["sum_meas"] += b
                per_array[k]["sum_bmin"] += M.b_min(d, w)
                per_array[k]["sum_bslice"] += M.b_slice(d, w)

    res = {"mlab_bits_fitted_r1": mlab_fit, "n_records": len(recs), "n_cal": len(cal), "n_val_hyrank": len(val),
           "rom_depth_min": M.ROM_DEPTH_MIN, "threshold_search": thr, "rom_depths_by_placement": rom_depths,
           "mapping_exceptions": map_exceptions,
           "placement": {" / ".join(k): dict(v) for k, v in sorted(placement.items())},
           "per_array_blocks": {k: dict(v) for k, v in sorted(per_array.items())}}
    for name, rows in (("cal", cal), ("val_hyrank", val), ("all", recs)):
        res[name] = {k: stats(rows, k) for k in ("r1_1280", "r1_fit", "r2_point", "r2_upper", "r2_upper_allrom")}
        res[name]["point_under"] = sum(x["r2_point"] < x["m20k"] for x in rows)
        res[name]["upper_violations"] = sum(x["r2_upper"] < x["m20k"] for x in rows)
        res[name]["upper_allrom_violations"] = sum(x["r2_upper_allrom"] < x["m20k"] for x in rows)
        res[name]["upper_slack_pct_mean"] = 100 * st.mean((x["r2_upper"] - x["m20k"]) / x["m20k"] for x in rows)
        res[name]["fit_class_errors_point"] = sum((x["r2_point"] <= BUDGET) != (x["m20k"] <= BUDGET) for x in rows)
        res[name]["fits_certified_by_upper"] = sum(x["r2_upper"] <= BUDGET for x in rows)
        res[name]["fits_measured"] = sum(x["m20k"] <= BUDGET for x in rows)

    # ---- 4. HyRANK packs (one row per pack; fitter seeds may differ)
    hy = json.loads((V3 / "06_Results/statistics/hyrank_hw.json").read_text())
    label = {c["pack"]: (cid, c.get("label")) for cid, c in hy["candidates"].items()}
    packs = defaultdict(list)
    for x in val:
        packs[x["case"]].append(x)
    hrows = []
    for case, xs in sorted(packs.items()):
        xs.sort(key=lambda z: z["seed"])
        x0 = xs[0]
        hrows.append({"pack": case, "cand": label.get(case, (None, None))[0], "label": label.get(case, (None, None))[1],
                      "measured_by_seed": [z["m20k"] for z in xs], "r1_1280": x0["r1_1280"], "r1_fit": x0["r1_fit"],
                      "r2_point": x0["r2_point"], "r2_upper": x0["r2_upper"]})
    res["hyrank_packs"] = hrows
    mx = [max(h["measured_by_seed"]) for h in hrows]
    res["hyrank_pack_summary"] = {
        k: {"mae_vs_max_seed": st.mean(abs(h[k] - m) for h, m in zip(hrows, mx)),
            "under_vs_max_seed": sum(h[k] < m for h, m in zip(hrows, mx)),
            "over_vs_max_seed": sum(h[k] > m for h, m in zip(hrows, mx)),
            "max_abs": max(abs(h[k] - m) for h, m in zip(hrows, mx))}
        for k in ("r1_1280", "r1_fit", "r2_point", "r2_upper")}

    # ---- 5. board designs (accelerator core part only; held out)
    brows = []
    for name in ("hyrank_K2", "hyrank_K5", "hyrank_K6", "hyrank_K1", "so2sat_F", "eurosat_cf1", "syn202"):
        p = json.loads((V3 / "11_Board_Validation/packs" / name / "m4.json").read_text())["params"]
        rpts = sorted((V3 / "11_Board_Validation/quartus" / name).glob("r1_*_s1/*.fit.rpt"))
        assert len(rpts) == 1, (name, rpts)
        per, other, nphys = measured(rpts[0], prefix="|u_m4|")
        core = sum(per.values())
        brows.append({"name": name, "m20k_core_fit": core, "m20k_design_fit": nphys, "r1_1280": M.legacy_m20k(p, 1280),
                      "r1_fit": M.legacy_m20k(p, mlab_fit), "r2_point": M.m20k_point(p), "r2_upper": M.m20k_upper(p),
                      "unlisted": [n for n in per if n not in {m[1] for m in M.inventory(p)}]})
    res["board"] = brows

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memory_model.json").write_text(json.dumps(res, indent=1))

    # ---- markdown
    def row(nm, s):
        return (f"| {nm} | {s['n']} | {s['mae']:.2f} | {s['bias']:+.2f} | {s['max_abs']} | {s['mape_pct']:.1f} | "
                f"{s['under']} / {s['equal']} / {s['over']} |")
    L = ["# Block-memory model: check against the recorded compilations", "",
         "Generated by `scripts/analysis/memory_model_check.py` (read-only; no synthesis or simulation).", "",
         f"Records: {len(recs)} successful core-only compilations ({len(cal)} calibration, {len(val)} HyRANK held out), "
         f"plus {len(brows)} board designs (held out). R1 MLAB threshold as fitted: {mlab_fit} bits.", "",
         "## Where the fitter placed each array", "",
         "| Unit / array / class | placement counts |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in res["placement"].items()]
    L += ["", f"ROM depth threshold (one parameter, calibration set): {M.ROM_DEPTH_MIN}. Mapping errors by candidate "
          "(calibration / HyRANK):", "",
          "| ROM_DEPTH_MIN | cal errors | val errors |", "|---|---|---|"]
    L += [f"| {d} | {v['cal_mapping_errors']} | {v['val_mapping_errors']} |" for d, v in thr.items()]
    L += ["", f"Mapping exceptions at the chosen threshold: {len(map_exceptions)}", ""]
    L += [f"- {e['set']} {e['case']} seed {e['seed']}: {e['array']} {e['depth']}x{e['width']} "
          f"(design total {e['measured_m20k_total']} M20K)" for e in map_exceptions]
    L += ["", "## Total M20K: prediction error (pred - measured)", "",
          "| Set / model | n | MAE | bias | max abs | MAPE % | under / equal / over |", "|---|---|---|---|---|---|---|"]
    for nm in ("cal", "val_hyrank", "all"):
        for k in ("r1_1280", "r1_fit", "r2_point", "r2_upper", "r2_upper_allrom"):
            L.append(row(f"{nm} / {k}", res[nm][k]))
    for nm in ("cal", "val_hyrank", "all"):
        r = res[nm]
        L.append(f"\n{nm}: R2 point model below the fitter in {r['point_under']} records; "
                 f"b_max-bound violations {r['upper_violations']} (all-ROM variant "
                 f"{r['upper_allrom_violations']}); mean slack of the bound {r['upper_slack_pct_mean']:.1f} %; "
                 f"fit-class errors of the point model {r['fit_class_errors_point']}; configurations certified to fit "
                 f"by the bound {r['fits_certified_by_upper']} of {r['fits_measured']} that fit.")
    L += ["", "## Blocks per M20K array: fitter vs b_min, b_slice and b_max", "",
          "| Array | n | = b_min | > b_min | < b_min | = b_slice | > b_slice | > b_max | measured / b_min / b_slice |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["per_array_blocks"].items():
        L.append(f"| {k} | {v['n']} | {v.get('eq_bmin', 0)} | {v.get('above_bmin', 0)} | {v.get('below_bmin', 0)} | "
                 f"{v.get('eq_bslice', 0)} | {v.get('above_bslice', 0)} | {v.get('above_bmax', 0)} | "
                 f"{v['sum_meas']} / {v['sum_bmin']} / {v['sum_bslice']} |")
    tot = {k: sum(v.get(k, 0) for v in res["per_array_blocks"].values()) for k in ("n", "eq_bslice", "above_bslice")}
    res["per_array_totals"] = tot
    L.append(f"\nAll M20K arrays: {tot['n']}; b_slice exact for {tot['eq_bslice']}; fitter above b_slice for "
             f"{tot['above_bslice']}.")
    L += ["", "## HyRANK packs (held out)", "",
          "| Cand | Label | Measured (seeds) | R1 @1280 | R1 @fitted | R2 point | R2 upper |", "|---|---|---|---|---|---|---|"]
    L += [f"| {h['cand']} | {h['label']} | {h['measured_by_seed']} | {h['r1_1280']} | {h['r1_fit']} | {h['r2_point']} | "
          f"{h['r2_upper']} |" for h in hrows]
    L += ["", "| Model | MAE vs largest per-seed count | under | over | max abs |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['mae_vs_max_seed']:.2f} | {v['under_vs_max_seed']} | {v['over_vs_max_seed']} | {v['max_abs']} |"
          for k, v in res["hyrank_pack_summary"].items()]
    L += ["", "## Board designs (accelerator core part of the fitter report; held out)", "",
          "| Design | Core M20K (fit) | Design M20K | R1 @1280 | R1 @fitted | R2 point | R2 upper |", "|---|---|---|---|---|---|---|"]
    L += [f"| {b['name']} | {b['m20k_core_fit']} | {b['m20k_design_fit']} | {b['r1_1280']} | {b['r1_fit']} | "
          f"{b['r2_point']} | {b['r2_upper']} |" for b in brows]
    (OUT / "memory_model.json").write_text(json.dumps(res, indent=1))
    (OUT / "memory_model.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
