"""
TB1 evaluation on VAL (01_Protocols/SO2SAT_TB1_PROTOCOL.md). The test split is never read.

  v3x py scripts/tb1_eval.py --variants F        one process per dataset (orig_pipeline.install: one dataset per process)
  v3x py scripts/tb1_eval.py --variants P8
  v3x py scripts/tb1_eval.py --variants Xp X     X' and X share so2sat_perband_mse6_b6
  v3x py scripts/tb1_eval.py --variants R8
  v3x py scripts/tb1_eval.py --combine           statistics, registered decision rules (only when every record exists)

Per integer model (snapshot E_f in {5, 20, 50} x QAT E_q): rebuilt from qat.pt as S1 does and checked against the job's
reported val_qat_int (stop on mismatch); integer top-1, macro-F1, per-class F1, accuracy per val city (10 cities),
worst-city and city-mean accuracy. Per float run: the val learning curve (every epoch) and the train (20,000 fixed
non-augmented images) - val gap at each snapshot.
-> 06_Results/statistics/tb1_part_<variants>.json, tb1.json; 06_Results/tables/tb1_val.md
"""
import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

SATX = Path(os.environ["SATX_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "scripts"))
STATS = V3 / "06_Results/statistics"
SEEDS = [0, 1, 2]
SNAPS = [5, 20, 50]
VAR = {"F": "so2sat_global_max_b8", "P8": "so2sat_perband_mse_b8", "Xp": "so2sat_perband_mse6_b6",
       "X": "so2sat_perband_mse6_b6", "R8": "so2sat_perband_q9999_b8"}
ARCH = {"B": "f16", "E": "f24e"}
LABEL = {"F": "F", "P8": "P8", "Xp": "X′", "X": "X", "R8": "R8"}
CONTRASTS = [("X", "Xp"), ("Xp", "F"), ("P8", "F"), ("R8", "F"), ("R8", "P8")]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def qats(arm, k, e):
    return [5, 10] if e == 50 and (arm == "B" or k == 0) else [5]


def evaluate(variants):
    import numpy as np
    import torch
    ds = {VAR[v] for v in variants}
    assert len(ds) == 1
    ds = ds.pop()
    from final_eval import integer_model, metrics
    from integer_reference.orig_pipeline import install, pipeline_root
    install(ds)
    from dataloaders.eurosat import info
    from flow.quant import N_CAL, int_forward
    import so2sat
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = so2sat.load(ds, dev)
    x_cal = data["train"][0][:N_CAL]
    x, y = data["val"]
    y_np = y.cpu().numpy()
    is_val = np.load(so2sat.C / "all_train_is_val.npy")
    city = np.load(so2sat.C / "all_train_city.npy")[np.nonzero(is_val)[0]]
    cities = sorted(set(city.tolist()))
    k_cls = info(ds)["classes"]
    root = pipeline_root(ds) / "runs"
    per, checks, curves = {}, [], {}
    for v in variants:
        for arm, arch in ARCH.items():
            for k in SEEDS:
                base = f"tb1_{v}_{arch}_s{k}"
                hist = json.loads((root / base / "result.json").read_text())["history"]
                curves.setdefault(v, {}).setdefault(arm, {})[k] = [r["val_acc"] for r in hist]
                for e in SNAPS:
                    run = f"{base}_e{e:03d}"
                    snap = json.loads((root / run / "result.json").read_text())
                    for q in qats(arm, k, e):
                        tag = "w4a6" + ("" if q == 5 else f"_q{q}")
                        qq, reported, _ = integer_model(ds, run, tag, x_cal)
                        with torch.no_grad():
                            pred = torch.cat([int_forward(qq, x[i:i + 1000]).argmax(1)
                                              for i in range(0, len(x), 1000)]).cpu().numpy()
                        m = metrics(pred, y_np, k_cls)
                        ok = abs(m["top1"] - reported) < 0.5 / len(y_np)
                        checks.append({"run": run, "qat": tag, "reported": reported, "rebuilt": m["top1"], "match": ok})
                        if not ok:
                            raise SystemExit(f"{run} {tag}: rebuilt {m['top1']} != reported {reported}")
                        pc = {c: float((pred[city == c] == y_np[city == c]).mean()) for c in cities}
                        m.update(city_acc=pc, worst_city=min(pc.values()), city_mean=float(np.mean(list(pc.values()))),
                                 float_val=snap["final_val_acc"], train_eval=snap["train_eval_acc"])
                        for kk in ("confusion", "per_class_precision", "per_class_recall"):
                            m.pop(kk)
                        per.setdefault(v, {}).setdefault(arm, {}).setdefault(str(e), {}).setdefault(str(q), {})[k] = m
                        print(f"{v} {arm} s{k} e{e} q{q}: int {100 * m['top1']:.2f} F1 {100 * m['macro_f1']:.2f} "
                              f"worst-city {100 * m['worst_city']:.1f} float {100 * snap['final_val_acc']:.2f}", flush=True)
    out = {"dataset": ds, "variants": variants, "n_val": int(len(y_np)), "cities": cities,
           "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rebuild_checks": checks,
           "per_seed": per, "curves": curves}
    (STATS / f"tb1_part_{'_'.join(variants)}.json").write_text(json.dumps(out, indent=1))


def stats(d):
    n = len(d)
    m = st.mean(d)
    if n < 2:
        return {"n": n, "mean": m}
    sd = st.stdev(d)
    h = T95[n - 1] * sd / n ** 0.5
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - h, m + h], "significant_95": m - h > 0 or m + h < 0}


def combine():
    per, checks, curves = {}, [], {}
    for part in ("F", "P8", "Xp_X", "R8"):
        p = STATS / f"tb1_part_{part}.json"
        if not p.exists():
            raise SystemExit(f"missing {p.name}: the decision rules are applied only to the complete pilot")
        d = json.loads(p.read_text())
        per.update(d["per_seed"])
        curves.update(d["curves"])
        checks += d["rebuild_checks"]
    acc = lambda v, a, e, q, key="top1": {int(k): 100 * m[key] for k, m in per[v][a][str(e)][str(q)].items()}  # noqa: E731
    cell = {v: {a: {e: {q: {key: stats(list(acc(v, a, e, q, key).values()))
                            for key in ("top1", "macro_f1", "worst_city", "city_mean", "float_val", "train_eval")}
                        for q in ([5, 10] if e == 50 else [5]) if str(q) in per[v][a][str(e)]}
                    for e in SNAPS} for a in ARCH} for v in VAR}
    budget = {v: {a: {e: stats([acc(v, a, e, 5)[k] - acc(v, a, 5, 5)[k] for k in SEEDS]) for e in (20, 50)}
                  for a in ARCH} for v in VAR}
    contr = {a: {e: {f"{x}-{y}": stats([acc(x, a, e, 5)[k] - acc(y, a, e, 5)[k] for k in SEEDS]) for x, y in CONTRASTS}
                 for e in SNAPS} for a in ARCH}
    qat_b = {v: stats([acc(v, "B", 50, 10)[k] - acc(v, "B", 50, 5)[k] for k in SEEDS]) for v in VAR}
    # ---------------------------------------------------------------- registered decision rules (applied once)
    mean_e = {e: st.mean(cell[v][a][e][5]["top1"]["mean"] for v in VAR for a in ARCH) for e in SNAPS}
    best = max(mean_e.values())
    e_star = min(e for e in SNAPS if mean_e[e] >= best - 0.3)
    q_star = 10 if st.mean(qat_b[v]["mean"] for v in VAR) >= 0.3 else 5
    material, why = False, []
    for a in ARCH:
        for c in contr[a][5]:
            d5, ds_ = contr[a][5][c]["mean"], contr[a][e_star][c]["mean"]
            if abs(ds_ - d5) >= 1.0 or (d5 * ds_ < 0 and abs(ds_) >= 0.5):
                material = True
                why.append(f"{a} {c}: {d5:+.2f} at E_f=5 -> {ds_:+.2f} at E*={e_star}")
        gain = st.mean(cell[v][a][e_star][5]["top1"]["mean"] - cell[v][a][5][5]["top1"]["mean"] for v in VAR)
        if gain >= 1.0:
            material = True
            why.append(f"{a}: mean integer accuracy +{gain:.2f} at E*={e_star}")
    r8 = any(cell["R8"][a][e_star][5]["top1"]["mean"] >= cell["F"][a][e_star][5]["top1"]["mean"] for a in ARCH)
    rules = {"mean_int_acc_by_budget": mean_e, "E_star": e_star, "Eq_star": q_star,
             "qat10_minus_5_armB_mean": st.mean(qat_b[v]["mean"] for v in VAR), "material": material,
             "material_reasons": why, "R8_in_confirmatory": r8, "applied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = {"split": "val", "rebuild_checks_all_match": all(c["match"] for c in checks), "n_models": len(checks),
           "cells": cell, "budget_effect": budget, "contrasts": contr, "qat10_minus_qat5_armB": qat_b, "rules": rules,
           # part files are JSON: seed keys are strings (fix 2026-12-01; the first combine crashed here before any output)
           "curves_mean": {v: {a: [st.mean(curves[v][a][str(k)][i] for k in SEEDS) * 100 for i in range(50)] for a in ARCH}
                           for v in VAR}, "per_seed": per}
    (STATS / "tb1.json").write_text(json.dumps(out, indent=1))
    L = ["# TB1: training budget and input calibration on So2Sat VAL (development; test sealed)", "",
         f"Pre-registered protocol `01_Protocols/SO2SAT_TB1_PROTOCOL.md`. {len(checks)} integer models rebuilt, all match "
         f"their reported accuracy: {out['rebuild_checks_all_match']}. 3 seeds per cell: descriptive (mean ± sd; 95 % CI, "
         "t with 2 df); no equivalence or non-inferiority claim.", "",
         "## Integer top-1 % (w4a6, E_q = 5), mean ± sd over seeds 0–2", "",
         "| Arm | Variant | E_f = 5 | E_f = 20 | E_f = 50 | E_f = 50, E_q = 10 | macro-F1 at 5 / 20 / 50 | worst city at 5 / 50 | "
         "train − val gap (float) at 5 / 50 |", "|---|---|---|---|---|---|---|---|---|"]
    for a in ARCH:
        for v in VAR:
            c = cell[v][a]
            f = lambda e, q=5, k="top1": c[e][q][k]  # noqa: E731
            q10 = f"{f(50, 10)['mean']:.2f}" if 10 in c[50] else "–"
            L.append(f"| {a} | {LABEL[v]} | {f(5)['mean']:.2f} ± {f(5)['sd']:.2f} | {f(20)['mean']:.2f} ± {f(20)['sd']:.2f} | "
                     f"{f(50)['mean']:.2f} ± {f(50)['sd']:.2f} | {q10} | {f(5, 5, 'macro_f1')['mean']:.1f} / "
                     f"{f(20, 5, 'macro_f1')['mean']:.1f} / {f(50, 5, 'macro_f1')['mean']:.1f} | "
                     f"{f(5, 5, 'worst_city')['mean']:.1f} / {f(50, 5, 'worst_city')['mean']:.1f} | "
                     f"{f(5, 5, 'train_eval')['mean'] - f(5, 5, 'float_val')['mean']:.1f} / "
                     f"{f(50, 5, 'train_eval')['mean'] - f(50, 5, 'float_val')['mean']:.1f} |")
    L += ["", "## Paired contrasts (Δ points, mean [95 % CI], n = 3)", "",
          "| Arm | Contrast | E_f = 5 | E_f = 20 | E_f = 50 |", "|---|---|---|---|---|"]
    for a in ARCH:
        for c in contr[a][5]:
            x, y = c.split("-")
            L.append(f"| {a} | {LABEL[x]} − {LABEL[y]} | " + " | ".join(
                f"{contr[a][e][c]['mean']:+.2f} [{contr[a][e][c]['ci95'][0]:+.2f}, {contr[a][e][c]['ci95'][1]:+.2f}]"
                for e in SNAPS) + " |")
    L += ["", "## Budget effect (paired, Δ vs E_f = 5)", "", "| Arm | Variant | 20 − 5 | 50 − 5 |", "|---|---|---|---|"]
    for a in ARCH:
        for v in VAR:
            b = budget[v][a]
            L.append(f"| {a} | {LABEL[v]} | {b[20]['mean']:+.2f} [{b[20]['ci95'][0]:+.2f}, {b[20]['ci95'][1]:+.2f}] | "
                     f"{b[50]['mean']:+.2f} [{b[50]['ci95'][0]:+.2f}, {b[50]['ci95'][1]:+.2f}] |")
    L += ["", "## QAT budget (arm B, E_f = 50): E_q 10 − 5", "",
          *[f"- {LABEL[v]}: {qat_b[v]['mean']:+.2f} [{qat_b[v]['ci95'][0]:+.2f}, {qat_b[v]['ci95'][1]:+.2f}]" for v in VAR],
          "", "## Registered decision rules (applied once, by this script)", "",
          f"- Mean integer accuracy by float budget: " + ", ".join(f"{e}: {m:.2f}" for e, m in mean_e.items()),
          f"- **E\\* = {e_star}** (smallest budget within 0.3 points of the best); **E_q\\* = {q_star}** "
          f"(mean q10 − q5 on arm B: {rules['qat10_minus_5_armB_mean']:+.2f})",
          f"- **R-material: {'yes' if material else 'no'}**" + (": " + "; ".join(why) if why else ""),
          f"- R-variants: R8 {'joins' if r8 else 'does not join'} the confirmatory campaign"]
    (V3 / "06_Results/tables/tb1_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="*")
    p.add_argument("--combine", action="store_true")
    a = p.parse_args()
    combine() if a.combine else evaluate(a.variants)
