"""
Integer-model evaluation and the pre-registered statistics (04_Experiments/EuroSAT_RGB/STAGE1_PROTOCOL.md section 4).

  scripts/satx eval --dataset eurosat_rgb --split val            development numbers (any time)
  scripts/satx eval --dataset eurosat_rgb --freeze               writes the freeze record (all arms complete)
  scripts/satx eval --dataset eurosat_rgb --split test           ONCE, only after --freeze; refuses otherwise

Integer models are rebuilt exactly as tools/final_test.py does (QAT: qat.pt -> QATNet -> flow.quant.quantize with the
saved scales, checked against the run's own val_qat_int; A: post-training w8a8 on the first N_CAL train images),
through the injection shim. Per arm and seed: top-1, macro-F1, per-class precision / recall / F1, confusion matrix.
Comparisons (E-C, E-D, E-Et, D-B, X-A): paired by seed, mean, sd, 95 % two-sided t interval; non-inferiority
margin 1.0 point (lower bound of the 90 % interval > -1.0); TOST equivalence +-1.0 point (90 % interval inside).
-> 06_Results/statistics/<dataset>_<split>.json and 06_Results/tables/<dataset>_<split>.md
"""
import argparse
import hashlib
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

from integer_reference.orig_pipeline import install, pipeline_root

SATX = Path(os.environ["SATX_ROOT"])
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
T90 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833}
MARGIN = 1.0  # percentage points, pre-registered


def arms(dataset):
    root = pipeline_root(dataset)
    sel = root / "runs" / "analysis" / "selection.json"
    a = {"A": ("resnet8_f16", None), "B": ("resnet8_f16", "w4a6"), "C": ("resnet8_f16", "w6a6_hq0.80"),
         "D": ("resnet8_f24_spatial0.305_m8", "w4a6"), "Et": ("resnet8_f24_Ls8.s8.f16.s16.s40.s32", "w4a6")}
    if sel.exists():
        a["E"] = (f"resnet8_f24_L{json.loads(sel.read_text())['selected']}", "w4a6")
    return a


def integer_model(dataset, run, qat, x_cal):
    import flow.qat as Q
    from flow.quant import fold_resnet8, parse_config, quantize
    model, _ = Q.load_run(f"runs/{run}")
    slots = fold_resnet8(model)
    if qat is None:
        return quantize(slots, x_cal, *parse_config("w8a8")), None, model
    d = pipeline_root(dataset) / "runs" / "qat" / f"{run}_{qat}"
    ck = torch.load(d / "qat.pt", map_location="cpu")
    net = Q.QATNet(slots, ck["scales"], ck["w_bits"].__getitem__, ck["a_bits"].__getitem__)
    net.load_state_dict(ck["state_dict"])
    q = quantize(net.to_slots(slots), x_cal, ck["w_bits"], ck["a_bits"], act_scales=ck["scales"])
    return q, json.loads((d / "result.json").read_text())["val_qat_int"], model


def metrics(pred, y, k):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return {"top1": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()), "per_class_precision": prec.tolist(),
            "per_class_recall": rec.tolist(), "per_class_f1": f1.tolist(), "confusion": cm.tolist()}


def paired(a, b):
    """a, b: {seed: value in points} -> paired difference statistics of a - b"""
    s = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in s]
    n = len(d)
    out = {"seeds": s, "diffs_pts": d, "mean": st.mean(d) if d else None, "sd": st.stdev(d) if n > 1 else None}
    if n > 1:
        se = out["sd"] / n ** 0.5
        out["ci95"] = [out["mean"] - T95[n - 1] * se, out["mean"] + T95[n - 1] * se]
        out["ci90"] = [out["mean"] - T90[n - 1] * se, out["mean"] + T90[n - 1] * se]
        out["noninferior_margin_1pt"] = out["ci90"][0] > -MARGIN
        out["equivalent_tost_1pt"] = out["ci90"][0] > -MARGIN and out["ci90"][1] < MARGIN
        out["wording"] = ("non-inferior (1-pt margin)" + (" and equivalent (TOST)" if out["equivalent_tost_1pt"] else "")
                          if out["noninferior_margin_1pt"] else
                          "lower accuracy" if out["ci95"][1] < 0 else "comparable observed accuracy (no equivalence claim)")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--seeds", default="0,1,2,3,4")
    a = p.parse_args()
    install(a.dataset)
    from dataloaders.eurosat import info, load
    from flow.quant import N_CAL, accuracy, int_forward
    root = pipeline_root(a.dataset)
    freeze = SATX / "06_Results" / f"{a.dataset}_FREEZE.json"
    A = arms(a.dataset)
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.freeze:
        missing = [f"{arm}:{run}_s{k}" for arm, (run, qat) in A.items() for k in seeds
                   if not ((root / "runs" / "qat" / f"{run}_s{k}_{qat}" / "qat.pt").exists() if qat else
                           (SATX / "05_Checkpoints" / info(a.dataset)["dir"] / "pipeline" / "runs" / f"{run}_s{k}" / "final.pt").exists())]
        if missing or "E" not in A:
            raise SystemExit(f"cannot freeze: missing {missing[:10]}{' and arm E (selector)' if 'E' not in A else ''}")
        h = hashlib.sha256()
        for arm, (run, qat) in sorted(A.items()):
            for k in seeds:
                f = (root / "runs" / "qat" / f"{run}_s{k}_{qat}" / "qat.pt") if qat else \
                    (SATX / "05_Checkpoints" / info(a.dataset)["dir"] / "pipeline" / "runs" / f"{run}_s{k}" / "final.pt")
                h.update(f.read_bytes())
        freeze.write_text(json.dumps({"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": A,
                                      "seeds": seeds, "models_sha256": h.hexdigest()}, indent=1))
        print(f"frozen -> {freeze}")
        return 0
    if a.split == "test":
        if not freeze.exists():
            raise SystemExit("test split locked: run --freeze after all arms are complete")
        stats_p = SATX / "06_Results" / "statistics" / f"{a.dataset}_test.json"
        if stats_p.exists():
            raise SystemExit(f"test already evaluated once ({stats_p}); not rerun")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load(a.dataset, dev)
    x_cal = data["train"][0][:N_CAL]
    x, y = data[a.split]
    k = info(a.dataset)["classes"]
    per = {}
    for arm, (run, qat) in A.items():
        for s in seeds:
            try:
                q, reported, model = integer_model(a.dataset, f"{run}_s{s}", qat, x_cal)
            except FileNotFoundError:
                continue
            if reported is not None:
                v = accuracy(lambda xb: int_forward(q, xb), *data["val"])
                if v != reported:
                    raise SystemExit(f"{arm} seed {s}: rebuilt val {v} != reported {reported}")
            with torch.no_grad():
                pred = torch.cat([int_forward(q, x[i:i + 500]).argmax(1) for i in range(0, len(x), 500)]).cpu().numpy()
            m = metrics(pred, y.cpu().numpy(), k)
            per.setdefault(arm, {})[s] = m
            if arm == "A":  # FP32 reference of the dense f16 base (same float model as A-C)
                model = model.to(dev).eval()
                with torch.no_grad():
                    pf = torch.cat([model(x[i:i + 500].float()).argmax(1) for i in range(0, len(x), 500)]).cpu().numpy()
                per.setdefault("FP32", {})[s] = metrics(pf, y.cpu().numpy(), k)
            print(f"{arm} seed {s}: top1 {100 * m['top1']:.2f} macro-F1 {100 * m['macro_f1']:.2f}", flush=True)
    summary = {arm: {"seeds": sorted(v), "top1_mean": 100 * st.mean(m["top1"] for m in v.values()),
                     "top1_sd": 100 * st.stdev([m["top1"] for m in v.values()]) if len(v) > 1 else None,
                     "macro_f1_mean": 100 * st.mean(m["macro_f1"] for m in v.values()),
                     "per_class_f1_mean": np.mean([m["per_class_f1"] for m in v.values()], 0).tolist()}
               for arm, v in per.items()}
    t1 = {arm: {s: 100 * m["top1"] for s, m in v.items()} for arm, v in per.items()}
    mf = {arm: {s: 100 * m["macro_f1"] for s, m in v.items()} for arm, v in per.items()}
    comps = {}
    for x_, y_ in (("E", "C"), ("E", "D"), ("E", "Et"), ("D", "B"), ("Et", "C"), ("C", "A"), ("B", "A"), ("D", "A"),
                   ("E", "A"), ("A", "FP32")):
        if x_ in t1 and y_ in t1:
            comps[f"{x_}-{y_}"] = {"top1": paired(t1[x_], t1[y_]), "macro_f1": paired(mf[x_], mf[y_])}
    out = {"dataset": a.dataset, "split": a.split, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "arms": {k_: list(v) for k_, v in A.items()}, "summary": summary, "comparisons": comps, "per_seed": per,
           "margin_pts": MARGIN}
    sd = SATX / "06_Results" / "statistics"
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{a.dataset}_{a.split}.json").write_text(json.dumps(out, indent=1))
    lines = [f"# {a.dataset}: {a.split} split, integer models", "", "| Arm | Seeds | Top-1 (%) | Macro-F1 (%) |", "|---|---|---|---|"]
    for arm, s_ in summary.items():
        lines.append(f"| {arm} | {len(s_['seeds'])} | {s_['top1_mean']:.2f} ± {s_['top1_sd'] or 0:.2f} | {s_['macro_f1_mean']:.2f} |")
    lines += ["", "| Comparison | Paired diffs (pts) | Mean | 95 % CI | Reading |", "|---|---|---|---|---|"]
    for c, v in comps.items():
        t = v["top1"]
        if t.get("ci95"):
            lines.append(f"| {c} | {', '.join(f'{d:+.2f}' for d in t['diffs_pts'])} | {t['mean']:+.2f} | "
                         f"[{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}] | {t['wording']} |")
    (SATX / "06_Results" / "tables" / f"{a.dataset}_{a.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
