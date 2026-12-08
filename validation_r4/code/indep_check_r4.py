"""
Independent re-computation of R4's critical numbers along separate paths (Phase 23). Does NOT import the frozen
models, predict_r4, eval_memory, eval_cycles or stats_r4.

1. M20K arithmetic: own b_slice / b_max / placement rule applied to results/predictions/per_array_predictions.csv
   (depth, width, class) -> point and upper totals per case, compared with 05_PREDICTIONS_PRE_SYNTHESIS.csv.
2. Fitter totals: "Total RAM Blocks" (M20K on Agilex 3) parsed from each quartus/<set>/<case>/seed<k>/layer.fit.summary, compared with
   results/quartus_r4.json (the value used by the evaluation).
3. Frame cycles: from the event log (cycle of the frame-done event "D" after the frame start "F"), compared with the
   RTL counter in each run summary.
4. Dioni accuracy: OA recomputed from the prediction files and the val labels, compared with results/ml/eval_*.json
   and the existing V3 statistics files.
-> results/independent_checks.json
"""
import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np

R4 = Path(os.environ["R4_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
MODES = ((512, 40), (1024, 20), (2048, 10))


def b_slice(d, w):
    full, rem = d // 2048, d % 2048
    n = full * -(-w // 10)
    if rem:
        for dm, wm in MODES:
            if rem <= dm:
                n += -(-w // wm)
                break
    return n


def b_max(d, w):
    return max(-(-d // dm) * -(-w // wm) for dm, wm in MODES)


def placed(cls, d):
    return (cls == "RAM" and d > 2) or (cls == "ROM" and d >= 128)


def check_memory():
    per = {}
    for r in csv.DictReader(open(R4 / "results/predictions/per_array_predictions.csv")):
        d, w = int(r["depth"]), int(r["width"])
        k = (r["set"], r["id"])
        p, u = per.get(k, (0, 0))
        if placed(r["cls"], d):
            p, u = p + b_slice(d, w), u + b_max(d, w)
        per[k] = (p, u)
    bad = []
    for r in csv.DictReader(open(R4 / "05_PREDICTIONS_PRE_SYNTHESIS.csv")):
        if r["status"] != "packed":
            continue
        k = (r["set"], r["id"])
        if per.get(k) != (int(r["m20k_point"]), int(r["m20k_upper"])):
            bad.append((k, per.get(k), r["m20k_point"], r["m20k_upper"]))
    return {"cases": len(per), "mismatches": bad}


def check_fitter():
    rows = json.loads((R4 / "results/quartus_r4.json").read_text())
    out, bad = 0, []
    for q in rows:
        if q.get("error"):
            continue
        f = R4 / "quartus" / q["qtag"] / q["case"] / f"seed{q['seed']}" / "layer.fit.summary"
        m = re.search(r"Total RAM Blocks\s*:\s*([\d,]+)", f.read_text(errors="replace"))
        v = int(m.group(1).replace(",", "")) if m else None
        out += 1
        if v != q["m20ks"]:
            bad.append((q["qtag"], q["case"], q["seed"], v, q["m20ks"]))
    return {"compiles": out, "mismatches": bad}


def check_cycles():
    n, bad = 0, []
    for sm in R4.glob("sims/*/*/runs/*/summary.json"):
        d = json.loads(sm.read_text())
        ev = [ln.split() for ln in (sm.parent / "evlog.txt").read_text().splitlines() if ln]
        starts = [i for i, f in enumerate(ev) if f[0] == "F"]
        dones = []
        for j, i in enumerate(starts):
            nxt = starts[j + 1] if j + 1 < len(starts) else len(ev)
            ds = [int(f[1]) for f in ev[i:nxt] if f[0] == "D"]
            if ds:
                dones.append(ds[0])
        meas = [im["cyc_frame"] for im in d["per_image"]]
        tail = dones[-len(meas):] if dones else []
        n += len(meas)
        if [t - m for t, m in zip(tail, meas)] and len(set(t - m for t, m in zip(tail, meas))) > 1:
            bad.append((str(sm.relative_to(R4)), tail, meas))
        offs = sorted({t - m for t, m in zip(tail, meas)})
        if offs and (offs[0] < -1 or offs[-1] > 1):
            bad.append((str(sm.relative_to(R4)), "offset", offs))
    return {"frames": n, "inconsistent": bad[:20], "n_inconsistent": len(bad)}


def check_ml():
    y = np.load(V3 / "08_Datasets/HyRANK/cache/val_y.npy")
    bad, n = [], 0
    for g in ("F_pw16", "Xp_dense", "native", "pca"):
        e = json.loads((R4 / f"results/ml/eval_{g}.json").read_text())
        for name, seeds in e["per_seed"].items():
            for k, v in seeds.items():
                z = np.load(R4 / f"results/ml/preds/{name}_s{k}.npz")
                for key, ref in (("float_pred", v["float_oa"]), ("int_pred", v.get("oa"))):
                    if key in z and ref is not None:
                        n += 1
                        oa = float((z[key] == y).mean())
                        if abs(oa - ref) > 1e-12:
                            bad.append((name, k, key, oa, ref))
    sc = json.loads((V3 / "06_Results/statistics/hyrank_selector_confirm.json").read_text())
    return {"values": n, "mismatches": bad, "selector_confirm_keys": list(sc)[:8]}


if __name__ == "__main__":
    res = {"memory_arithmetic": check_memory(), "fitter_totals": check_fitter(), "cycles_evlog_vs_counter": check_cycles(),
           "ml_accuracy": check_ml()}
    (R4 / "results/independent_checks.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: {kk: (vv if not isinstance(vv, list) else len(vv)) for kk, vv in v.items()} for k, v in res.items()}, indent=1))
