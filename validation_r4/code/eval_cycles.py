"""
R4 E2 / E3 / E4 / E5 cycle and correctness evaluation (registered before the runs; protocol 03 sections E2-E5, E12).

For every run summary sims/<set>/<case>/runs/<run>/summary.json: frozen prediction at the run's offered rho (from
results/predictions/<set>.json; the model has no stall term), measured frame cycles per image, signed and relative error,
correctness (bit-exact checks, buffer-ownership violations, ext_conflict), source-queue and stall metrics.
Pattern classes and readings: ADEQUATE max |rel| <= 1 %, INADEQUATE > 5 %, APPROXIMATE otherwise.
E3: per workload, measured D / E latency ratio vs the frozen prediction; arm C where packed.
-> results/cycles/{runs.csv, cycles_eval.json}
"""
import csv
import json
from pathlib import Path

R4 = Path(__file__).resolve().parent.parent
SETS = ("e1", "e2", "e3", "e4v", "e5")


def pclass(arr, st):
    s = st.get("kind", "none")
    if s != "none":
        return "combined" if arr["kind"] != "periodic" else f"stall_{s}"
    return arr["kind"]


def reading(m):
    return "ADEQUATE" if m <= 0.01 else "INADEQUATE" if m > 0.05 else "APPROXIMATE"


def main():
    preds = {}
    for s in SETS:
        p = R4 / "results/predictions" / f"{s}.json"
        if p.exists():
            for r in json.loads(p.read_text())["records"]:
                if r["status"] == "packed":
                    preds[(s, r["id"])] = r["prediction"]
    rows = []
    for (s, cid), pr in preds.items():
        rdir = R4 / "sims" / s / cid / "runs"
        if not rdir.exists():
            continue
        cyc = {c["rho"]: c["frame_pred"] for c in pr["cycles"]}
        for sm in sorted(rdir.glob("*/summary.json")):
            d = json.loads(sm.read_text())
            arr, st = d["arrival"], d["stall"]
            rho = float(arr.get("rho", 1.0))
            pred = cyc.get(rho)
            restarted = bool(d.get("restart"))
            for im in d["per_image"]:
                meas = im["cyc_frame"]
                rows.append({"set": s, "case": cid, "run": d["run"], "image": im["n"], "arrival": arr["kind"], "rho": rho,
                             "arr_seed": arr.get("seed"), "stall": st.get("kind", "none"), "stall_seed": st.get("seed"),
                             "class": pclass(arr, st), "post_restart": restarted and im["n"] == 0,
                             "core_cycles_at_abort": (d.get("restart") or {}).get("core_cycles_at_abort"),
                             "buffers": d["buffers"], "mode": d["stem_mode"], "tf": d["tf"],
                             "n_tiles": d["n_tiles"], "pred": pred, "meas": meas,
                             "err": None if pred is None else pred - meas,
                             "rel": None if pred is None else (pred - meas) / meas,
                             "pass": d["pass"], "buffer_violations": im.get("buffer_violations"),
                             "ext_conflict": im.get("ext_conflict"), "accepted_rate": im.get("accepted_rate"),
                             "offered_rate": im.get("offered_rate"), "src_max_queue": im.get("src_max_queue"),
                             "src_starved": im.get("src_starved"), "src_backpressured": im.get("src_backpressured"),
                             "src_stall_cycles": im.get("src_stall_cycles"), "in_stall": im.get("in_stall"),
                             "core_wait": im.get("cyc_core_wait"), "stream_wait": im.get("cyc_stream_wait"),
                             "overlap": im.get("cyc_overlap"), "words": im.get("input_words_sent")})
    out = R4 / "results/cycles"
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "runs.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    res = {"n_runs": len({(r["set"], r["case"], r["run"]) for r in rows}), "n_images": len(rows),
           "all_pass": all(r["pass"] for r in rows), "failures": [(r["set"], r["case"], r["run"]) for r in rows if not r["pass"]],
           "buffer_violations": sum(r["buffer_violations"] or 0 for r in rows)}
    # Amendment 2: the cycle prediction is for frames started from idle; the first frame after a mid-frame abort
    # (restart check) also waits for the aborted frame's core run, which finishes in the background. Those frames are
    # reported separately as restart latency and excluded from the adequacy statistics.
    pr = [r for r in rows if r["post_restart"]]
    res["post_restart_frames"] = {"n": len(pr), "exact": sum(1 for r in pr if r["err"] == 0),
                                  "extra_cycles": [(r["set"], r["case"], -r["err"], r["core_cycles_at_abort"]) for r in pr if r["err"]],
                                  "max_rel_excess": max((-r["rel"] for r in pr), default=None)}
    clean = [r for r in rows if r["run"] == "clean" and not r["post_restart"]]
    res["clean_runs"] = {"n_images": len(clean), "exact": sum(1 for r in clean if r["err"] == 0),
                         "max_abs_rel": max((abs(r["rel"]) for r in clean if r["rel"] is not None), default=None),
                         "by_set": {s: {"n": sum(1 for r in clean if r["set"] == s),
                                        "exact": sum(1 for r in clean if r["set"] == s and r["err"] == 0),
                                        "max_abs_rel": max((abs(r["rel"]) for r in clean if r["set"] == s), default=None)}
                                    for s in SETS}}
    e2 = [r for r in rows if r["run"].startswith("e2_")]
    cls = {}
    for r in e2:
        cls.setdefault(r["class"], []).append(r)
    res["e2"] = {}
    for c, rr in sorted(cls.items()):
        m = max(abs(r["rel"]) for r in rr)
        by_rho = {}
        for r in rr:
            by_rho.setdefault(r["rho"], []).append(r["rel"])
        res["e2"][c] = {"n": len(rr), "max_abs_rel": m, "mean_rel": sum(r["rel"] for r in rr) / len(rr),
                        "reading": reading(m), "max_abs_rel_by_rho": {k: max(abs(x) for x in v) for k, v in sorted(by_rho.items())},
                        "worst": max(rr, key=lambda r: abs(r["rel"]))["case"] + "/" + max(rr, key=lambda r: abs(r["rel"]))["run"]}
    e3 = {}
    for r in rows:
        if r["set"] != "e3":
            continue
        wid, arm = r["case"].rsplit("_", 1)
        e3.setdefault(wid, {}).setdefault(r["run"], {})[arm] = r
    res["e3"] = {}
    for wid, runs in e3.items():
        o = {}
        for run, arms in runs.items():
            if "D" in arms and "E" in arms:
                D, E = arms["D"], arms["E"]
                o[run] = {"meas_D": D["meas"], "meas_E": E["meas"], "meas_ratio_D_over_E": D["meas"] / E["meas"],
                          "pred_D": D["pred"], "pred_E": E["pred"], "pred_ratio": D["pred"] / E["pred"],
                          "rel_err_D": D["rel"], "rel_err_E": E["rel"], "pass_D": D["pass"], "pass_E": E["pass"],
                          "src_max_queue_D": D["src_max_queue"], "src_max_queue_E": E["src_max_queue"]}
            if "C" in arms:
                o.setdefault(run, {}).update(meas_C=arms["C"]["meas"], pred_C=arms["C"]["pred"], rel_err_C=arms["C"]["rel"])
        res["e3"][wid] = o
    (out / "cycles_eval.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "e3"}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
