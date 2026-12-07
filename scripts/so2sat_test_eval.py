"""
So2Sat FINAL TEST evaluation (06_Results/V3_FREEZE_DRAFT/FINAL_TEST_PROTOCOL.md §1-§2).

Runs only after the owner has approved the freeze package. The test is reached only through so2sat.load_sealed_test(),
which refuses unless 06_Results/V3_FREEZE.json exists and SATX_SEALED_EVAL equals its sha256, and which logs every
attempt in 08_Datasets/So2Sat_LCZ42/sealed/ACCESS_LOG.jsonl. This script's sha256 is recorded in the freeze package
before any run.

  v3x py scripts/so2sat_test_eval.py --experiment s1|tbc --variants F        one dataset per process (part)
  v3x py scripts/so2sat_test_eval.py --experiment s1|tbc --variants P8
  v3x py scripts/so2sat_test_eval.py --experiment s1|tbc --variants Xp X
  v3x py scripts/so2sat_test_eval.py --experiment tbc --variants R8
  v3x py scripts/so2sat_test_eval.py --experiment s1|tbc --combine

Per model: the integer model is rebuilt exactly as for VAL and must reproduce its recorded VAL top-1 (consistency),
then the test predictions are computed once. Registered comparisons and statistics as in the experiment's protocol
(final_eval.paired, margin 1 point); secondary: two-level bootstrap over seeds x test cities (10,000, rng 11).
Reported per model: top-1, macro-F1 as registered (final_eval.metrics: mean F1 over all 17 classes) and over the
classes present in the test reference (identical when all 17 occur), per-class precision / recall / F1 / support,
the confusion matrix, per-city accuracy. Per configuration: VAL -> test change (points).
Outputs go under $SATX_TEST_OUT (default 06_Results; the preflight dry run on VAL uses a scratch directory):
-> statistics/so2sat_test_<exp>_part_<variants>.json, so2sat_test_<exp>.json, tables/so2sat_test_<exp>.md,
   raw/so2sat_test_preds/<exp>/
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SATX = Path(os.environ["SATX_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "scripts"), str(Path(os.environ["SS_ROOT"]) / "spectral")]
OUT = Path(os.environ.get("SATX_TEST_OUT") or V3 / "06_Results")
STATS_IN = V3 / "06_Results/statistics"  # VAL records (read only)
STATS, TABLES, PRED_ROOT = OUT / "statistics", OUT / "tables", OUT / "raw/so2sat_test_preds"
VAR = {"F": "so2sat_global_max_b8", "P8": "so2sat_perband_mse_b8", "Xp": "so2sat_perband_mse6_b6",
       "X": "so2sat_perband_mse6_b6", "R8": "so2sat_perband_q9999_b8"}
EXP = {
    "s1": {"seeds": [0, 1, 2, 3, 4], "variants": ["F", "P8", "Xp", "X"],
           "arms": {"A": ("f16", None), "B": ("f16", "w4a6"), "C": ("f16", "w6a6_hq0.80"), "D": ("f24u", "w4a6"),
                    "Et": ("f24t", "w4a6"), "E": ("f24e", "w4a6")},
           "run": lambda v, arch, k: f"s1_{v}_{arch}_s{k}",
           "within": [("E", "C"), ("E", "D"), ("E", "Et"), ("D", "B"), ("C", "A")],
           "across": [("P8", "F"), ("Xp", "F"), ("X", "Xp"), ("X", "P8")], "val_parts": "s1_val_part_*.json"},
    "tbc": {"seeds": [5, 6, 7, 8, 9], "variants": ["F", "P8", "Xp", "X", "R8"],
            "arms": {"A": ("f16", None), "B": ("f16", "w4a6"), "C": ("f16", "w6a6_hq0.80"), "E": ("f24e", "w4a6")},
            "run": lambda v, arch, k: f"tbc_{v}_{arch}_s{k}_e020",
            "within": [("E", "C"), ("C", "A")],
            "across": [("P8", "F"), ("Xp", "F"), ("X", "Xp"), ("X", "P8"), ("R8", "F"), ("R8", "P8")],
            "val_parts": "tbc_val_part_*.json"}}
NBOOT, MARGIN, K_CLS = 10_000, 1.0, 17


def val_record(exp):
    """{(variant, arm, seed): VAL metrics} from the experiment's VAL parts"""
    rec = {}
    for p in glob.glob(str(STATS_IN / EXP[exp]["val_parts"])):
        for v, arms in json.loads(Path(p).read_text())["per_seed"].items():
            for a, seeds in arms.items():
                for k, m in seeds.items():
                    rec[(v, a, int(k))] = m
    return rec


def test_cities():
    """city of every test patch (metadata, not labels). The preflight dry run substitutes the VAL cities."""
    import so2sat
    return np.load(so2sat.C / "test_city.npy")


def part(exp, variants):
    import torch
    from final_eval import integer_model, metrics
    from integer_reference.orig_pipeline import install
    E = EXP[exp]
    ds = {VAR[v] for v in variants}
    assert len(ds) == 1, "one dataset per process"
    ds = ds.pop()
    install(ds)
    from flow.quant import N_CAL, int_forward
    import so2sat
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = so2sat.load(ds, dev)
    x_cal = data["train"][0][:N_CAL]
    xv, yv = data["val"]
    rec = val_record(exp)
    models, checks = [], []
    for v in variants:
        for arm, (arch, qat) in E["arms"].items():
            for k in E["seeds"]:
                run = E["run"](v, arch, k)
                q, _, _ = integer_model(ds, run, qat, x_cal)
                with torch.no_grad():
                    pv = torch.cat([int_forward(q, xv[i:i + 1000]).argmax(1) for i in range(0, len(xv), 1000)])
                acc = float((pv == yv).float().mean())
                ok = abs(acc - rec[(v, arm, k)]["top1"]) <= 0.5 / len(yv)
                checks.append({"variant": v, "arm": arm, "seed": k, "run": run, "recorded_val": rec[(v, arm, k)]["top1"],
                               "rebuilt_val": acc, "match": ok})
                if not ok:
                    raise SystemExit(f"{v} {arm} s{k}: rebuilt VAL {acc} != recorded {rec[(v, arm, k)]['top1']}")
                models.append((v, arm, k, run, q))
    xt, yt = so2sat.load_sealed_test(ds, purpose=f"FINAL TEST {exp} {'+'.join(variants)} (V3_FREEZE approved)",
                                     device=dev)
    yt_np = yt.cpu().numpy()
    present = np.nonzero(np.bincount(yt_np, minlength=K_CLS))[0]
    cities, cidx = np.unique(test_cities(), return_inverse=True)
    assert len(cidx) == len(yt_np), "city array and test labels differ in length"
    n_city = np.bincount(cidx, minlength=len(cities))
    out_dir = PRED_ROOT / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    per = {}
    for v, arm, k, run, q in models:
        with torch.no_grad():
            pt = torch.cat([int_forward(q, xt[i:i + 1000]).argmax(1) for i in range(0, len(xt), 1000)]).cpu().numpy()
        cbc = np.bincount(cidx, weights=(pt == yt_np), minlength=len(cities))
        # per-city correct counts for the bootstrap: the combine step never reads the sealed labels itself
        np.savez_compressed(out_dir / f"{v}_{arm}_s{k}.npz", pred=pt.astype(np.uint8), correct_by_city=cbc)
        m = metrics(pt, yt_np, K_CLS)  # registered: top1, macro_f1 (all 17), per-class P / R / F1, confusion
        m["macro_f1_present"] = float(np.mean(np.asarray(m["per_class_f1"])[present]))
        m["per_class_support"] = np.bincount(yt_np, minlength=K_CLS).tolist()
        m["city_acc"] = {str(c): float(cbc[i] / n_city[i]) for i, c in enumerate(cities)}
        per.setdefault(v, {}).setdefault(arm, {})[k] = m
    STATS.mkdir(parents=True, exist_ok=True)
    (STATS / f"so2sat_test_{exp}_part_{'_'.join(variants)}.json").write_text(json.dumps(
        {"experiment": exp, "dataset": ds, "variants": variants, "n_test": int(len(yt_np)),
         "classes_present": [int(c) for c in present], "cities": [str(c) for c in cities],
         "n_by_city": n_city.tolist(), "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "val_rebuild_checks": checks, "per_seed": per}, indent=1))


def combine(exp):
    from final_eval import paired
    E = EXP[exp]
    per, meta = {}, None
    for p in glob.glob(str(STATS / f"so2sat_test_{exp}_part_*.json")):
        d = json.loads(Path(p).read_text())
        meta = meta or d
        assert d["cities"] == meta["cities"] and d["n_by_city"] == meta["n_by_city"], p
        for v, arms in d["per_seed"].items():
            per[v] = {a: {int(k): m for k, m in s.items()} for a, s in arms.items()}
    missing = [(v, a, k) for v in E["variants"] for a in E["arms"] for k in E["seeds"]
               if k not in per.get(v, {}).get(a, {})]
    assert not missing, f"incomplete model coverage: {missing[:5]} ({len(missing)} missing)"
    cities = meta["cities"]
    nc = np.asarray(meta["n_by_city"], float)
    pred_dir = PRED_ROOT / exp
    corr = lambda v, a, k: np.load(pred_dir / f"{v}_{a}_s{k}.npz")["correct_by_city"]  # noqa: E731
    rng = np.random.default_rng(11)
    W = rng.multinomial(len(cities), np.full(len(cities), 1 / len(cities)), size=NBOOT).astype(float)
    S = rng.integers(0, len(E["seeds"]), size=(NBOOT, len(E["seeds"])))
    den = W @ nc
    assert (den > 0).all(), "empty bootstrap denominator"

    def boot(v, a):
        acc = np.stack([(W @ corr(v, a, k)) / den for k in E["seeds"]], 1)
        return np.take_along_axis(acc, S, 1).mean(1)

    def comp(x, y_):
        t = paired({k: 100 * per[x[0]][x[1]][k]["top1"] for k in E["seeds"]},
                   {k: 100 * per[y_[0]][y_[1]][k]["top1"] for k in E["seeds"]})
        d = 100 * (boot(*x) - boot(*y_))
        t["city_bootstrap"] = {"ci95": np.percentile(d, [2.5, 97.5]).tolist(), "ci90": np.percentile(d, [5, 95]).tolist()}
        return t
    val = val_record(exp)
    mean = lambda xs: float(np.mean(xs))  # noqa: E731
    summ = {}
    for v in E["variants"]:
        for a in E["arms"]:
            s = [per[v][a][k] for k in E["seeds"]]
            summ.setdefault(v, {})[a] = {
                "top1_mean": mean([m["top1"] for m in s]), "macro_f1_mean": mean([m["macro_f1"] for m in s]),
                "macro_f1_present_mean": mean([m["macro_f1_present"] for m in s]),
                "val_top1_mean": mean([val[(v, a, k)]["top1"] for k in E["seeds"]]),
                "val_macro_f1_mean": mean([val[(v, a, k)]["macro_f1"] for k in E["seeds"]]),
                "per_class_f1_mean": np.mean([m["per_class_f1"] for m in s], 0).tolist(),
                "per_class_precision_mean": np.mean([m["per_class_precision"] for m in s], 0).tolist(),
                "per_class_recall_mean": np.mean([m["per_class_recall"] for m in s], 0).tolist(),
                "confusion_sum_over_seeds": np.sum([m["confusion"] for m in s], 0).tolist(),
                "city_acc_mean": {c: mean([m["city_acc"][c] for m in s]) for c in cities}}
            r = summ[v][a]
            r["val_to_test_top1_pts"] = 100 * (r["top1_mean"] - r["val_top1_mean"])
            r["val_to_test_macro_f1_pts"] = 100 * (r["macro_f1_mean"] - r["val_macro_f1_mean"])
    res = {"experiment": exp, "seeds": E["seeds"], "n_test": meta["n_test"], "classes_present": meta["classes_present"],
           "cities": cities, "n_by_city": meta["n_by_city"],
           "within": {v: {f"{a}-{b}": comp((v, a), (v, b)) for a, b in E["within"]} for v in E["variants"]},
           "across": {arm: {f"{a}-{b}": comp((a, arm), (b, arm)) for a, b in E["across"]} for arm in E["arms"]},
           "summary": summ}
    STATS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (STATS / f"so2sat_test_{exp}.json").write_text(json.dumps(res, indent=1))
    L = [f"# So2Sat FINAL TEST: experiment {exp} (seeds {E['seeds'][0]}–{E['seeds'][-1]}; registered comparisons; "
         "margin 1 point)", "",
         f"{meta['n_test']:,} test patches, {len(cities)} test cities; {len(meta['classes_present'])} of 17 classes "
         "present in the test reference. Integer models; means over seeds.", "",
         "| Variant | Arm | Test top-1 | VAL top-1 | VAL → test (pts) | Test macro-F1 (17) | macro-F1 (present) | "
         "VAL macro-F1 | Worst city |", "|---|---|---|---|---|---|---|---|---|"]
    for v in E["variants"]:
        for a in E["arms"]:
            r = summ[v][a]
            wc = min(r["city_acc_mean"], key=r["city_acc_mean"].get)
            L.append(f"| {v} | {a} | {100 * r['top1_mean']:.2f} | {100 * r['val_top1_mean']:.2f} | "
                     f"{r['val_to_test_top1_pts']:+.2f} | {100 * r['macro_f1_mean']:.2f} | "
                     f"{100 * r['macro_f1_present_mean']:.2f} | {100 * r['val_macro_f1_mean']:.2f} | "
                     f"{wc} {100 * r['city_acc_mean'][wc]:.1f} |")
    L += ["", "Readings from the registered seed-paired t intervals (significant = 95 % excludes 0; non-inferior = 90 % "
          "lower > −1; TOST = 90 % inside ±1). City bootstrap: secondary.", "",
          "| Comparison | Mean diff | 95 % (seed t) | 90 % (seed t) | Reading | 95 % (seed × city bootstrap) | "
          "90 % (seed × city bootstrap) |", "|---|---|---|---|---|---|---|"]
    for kind, blk in (("within", res["within"]), ("across", res["across"])):
        for g, cs in blk.items():
            for name, r in cs.items():
                cb = r["city_bootstrap"]
                L.append(f"| {kind} {g}: {name} | {r['mean']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                         f"[{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | {r['wording']} | "
                         f"[{cb['ci95'][0]:+.2f}, {cb['ci95'][1]:+.2f}] | [{cb['ci90'][0]:+.2f}, {cb['ci90'][1]:+.2f}] |")
    L += ["", "Per-city test accuracy (%, mean over seeds)", "",
          "| Variant | Arm | " + " | ".join(cities) + " |", "|---|---|" + "---|" * len(cities)]
    for v in E["variants"]:
        for a in E["arms"]:
            L.append(f"| {v} | {a} | " + " | ".join(f"{100 * summ[v][a]['city_acc_mean'][c]:.1f}" for c in cities) + " |")
    L += ["", "City sizes: " + ", ".join(f"{c} {n:,}" for c, n in zip(cities, meta["n_by_city"])) + "."]
    (TABLES / f"so2sat_test_{exp}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, choices=list(EXP))
    ap.add_argument("--variants", nargs="+", default=[])
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.combine:
        combine(a.experiment)
    else:
        part(a.experiment, a.variants)


if __name__ == "__main__":
    main()
