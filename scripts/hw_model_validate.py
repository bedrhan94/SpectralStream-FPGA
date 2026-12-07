"""
Calibration and validation of 02_Software/hw_cost_model.py against measurements (V3 §8: "treat analytical predictions
as estimates until validated").

  - M20K: every successful Quartus compile of a t2 pack (raw/quartus_net_v3.json, net_core_t / net_core_t2) and of an
    M4 pack (raw/quartus_m4.json): predicted from the pack's memory inventory vs the fitter's count. MLAB_BITS is fitted
    on the t2 packs only (calibration set) and then checked on the M4 packs (held out).
  - Frame cycles of M4 packs: the event-schedule model with overheads fitted on the CLEAN runs (no gaps / stalls) of
    the first half of the cases (sorted by name), validated on the other half; the gap / stall runs are reported
    separately (the model has no input gaps).
  - Fit (M20K <= 353) and the >= 250 MHz class: predicted vs measured where both exist.
-> 06_Results/statistics/hw_model_validation.json, 06_Results/tables/hw_model_validation.md
"""
import json
import os
import statistics
import sys
from pathlib import Path

V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "spectral"))  # release layout
import hw_cost_model as H  # noqa: E402


def t2_packs():
    out = []
    for r in json.loads((V3 / "06_Results/raw/quartus_net_v3.json").read_text()):
        if r.get("error"):
            continue
        sim = V3 / "03_RTL/sim/m3" / ("m3t2" if r["qtag"] == "m3t2" else "m3") / r["pack"]
        tj = json.loads((sim / "tile.json").read_text())
        out.append({"name": f"{r['qtag']}/{r['pack']}", "params": tj["params"], "kind": "t2", "m20k": r["m20ks"],
                    "fmax": r.get("reportable_fmax_mhz") or r["restricted_fmax_mhz"]})
    return out


def m4_packs():
    out = []
    p = V3 / "06_Results/raw/quartus_m4.json"
    if not p.exists():
        return out
    for r in json.loads(p.read_text()):
        if r.get("error"):
            continue
        sim = V3 / "03_RTL/sim/m4" / r["qtag"] / r["case"]
        mj = json.loads((sim / "m4.json").read_text())
        out.append({"name": f"{r['qtag']}/{r['case']}", "params": mj["params"], "kind": "m4", "m20k": r["m20ks"],
                    "fmax": r["reportable_fmax_mhz"]})
    return out


def err(rows):
    e = [r["pred"] - r["m20k"] for r in rows]
    return {"n": len(e), "mae": statistics.mean(abs(x) for x in e) if e else None,
            "max_abs": max((abs(x) for x in e), default=None),
            "mape_pct": 100 * statistics.mean(abs(r["pred"] - r["m20k"]) / r["m20k"] for r in rows) if rows else None}


def main():
    t2, m4 = t2_packs(), m4_packs()
    best = None
    for mb in (0, 320, 640, 1280, 2560, 5120, 10240, 20480):
        H.MLAB_BITS = mb
        e = statistics.mean(abs(H.m20k(H.memories(r["params"], r["kind"])) - r["m20k"]) for r in t2)
        if best is None or e < best[1]:
            best = (mb, e)
    H.MLAB_BITS = best[0]
    for r in t2 + m4:
        r["pred"] = H.m20k(H.memories(r["params"], r["kind"]))
        r["largest_mem_blocks"] = H.largest_memory_blocks(H.memories(r["params"], r["kind"]))
    res = {"mlab_bits_fitted": best[0], "m20k_t2_calibration": err(t2), "m20k_m4_heldout": err(m4)}
    # schedule model on M4 clean runs
    clean = []
    for d in sorted((V3 / "03_RTL/sim/m4/m4_clean").glob("*/summary.json")):
        s = json.loads(d.read_text())
        mj = json.loads((d.parent / "m4.json").read_text())
        # the first image after the test's mid-frame abort also waits for the aborted core run: use the steady-state
        # (minimum-cycle) image of each case
        im = min(s["per_image"], key=lambda x: x["cyc_frame"])
        clean.append({"case": d.parent.name, "mj": mj, "cyc": im["cyc_frame"], "stream": im["cyc_stream"],
                      "core": im["cyc_core"], "fc": im["cyc_fc"]})
    sched = {}
    if clean:
        cal, val = clean[::2], clean[1::2]
        ovp = statistics.mean((c["stream"] - sum((q["window"][1] - q["window"][0]) * (q["window"][3] - q["window"][2])
                                                  for q in c["mj"]["passes"]) * c["mj"]["params"]["S_NOG"]
                               * c["mj"]["params"]["KS"] ** 2 * c["mj"]["params"]["NG"]) / c["mj"]["n_passes"] for c in cal)
        ovl = statistics.mean((c["core"] - c["mj"]["body_mac_cycles"]) / (c["mj"]["n_tiles"] * c["mj"]["layers_body"])
                              for c in cal)
        ov = {"pass": ovp, "tile": 0.0, "layer": ovl, "fc": statistics.mean(c["fc"] for c in cal), "frame": 0.0}
        rows = []
        for c in clean:
            pred, _, _ = H.m4_schedule(c["mj"], ov)
            rows.append({"case": c["case"], "measured": c["cyc"], "predicted": round(pred),
                         "err_pct": 100 * (pred - c["cyc"]) / c["cyc"], "set": "cal" if c in cal else "val"})
        sched = {"overheads": ov, "rows": rows,
                 "val_mape_pct": statistics.mean(abs(r["err_pct"]) for r in rows if r["set"] == "val") if val else None,
                 "val_max_abs_pct": max((abs(r["err_pct"]) for r in rows if r["set"] == "val"), default=None)}
    res["schedule"] = sched
    res["packs"] = [{k: r[k] for k in ("name", "kind", "m20k", "pred", "largest_mem_blocks", "fmax")} for r in t2 + m4]
    # feasibility classes
    fit_err = [r for r in t2 + m4 if (r["pred"] <= 353) != (r["m20k"] <= 353)]
    res["fit_class_errors"] = len(fit_err)
    (V3 / "06_Results/statistics/hw_model_validation.json").write_text(json.dumps(res, indent=1))
    L = ["# Hardware cost model: calibration and validation", "",
         f"`02_Software/hw_cost_model.py`, `scripts/hw_model_validate.py`. MLAB threshold fitted on the t2 packs: "
         f"{best[0]} bits.", "",
         "| Set | n | M20K MAE | max abs | MAPE % |", "|---|---|---|---|---|"]
    for k in ("m20k_t2_calibration", "m20k_m4_heldout"):
        e = res[k]
        if e["n"]:
            L.append(f"| {k} | {e['n']} | {e['mae']:.1f} | {e['max_abs']} | {e['mape_pct']:.1f} |")
    if sched:
        L += ["", f"M4 frame-cycle schedule model (clean runs; overheads per pass {sched['overheads']['pass']:.0f}, "
              f"per layer {sched['overheads']['layer']:.1f}, fc {sched['overheads']['fc']:.0f} cycles, fitted on every "
              f"second run): validation MAPE {sched['val_mape_pct']:.2f} %, max {sched['val_max_abs_pct']:.2f} %.", "",
              "| Case | Measured | Predicted | Error % | Set |", "|---|---|---|---|---|"]
        L += [f"| {r['case']} | {r['measured']:,} | {r['predicted']:,} | {r['err_pct']:+.2f} | {r['set']} |" for r in sched["rows"]]
    L += ["", "| Pack | Measured M20K | Predicted | Largest memory (blocks) | Reportable MHz |", "|---|---|---|---|---|"]
    L += [f"| {r['name']} | {r['m20k']} | {r['pred']} | {r['largest_mem_blocks']} | {r['fmax']:.1f} |" for r in t2 + m4]
    (V3 / "06_Results/tables/hw_model_validation.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
