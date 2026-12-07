"""
Evaluation of the confirmatory campaign CF1 (01_Protocols/CONFIRMATORY_PROTOCOL.md).

  cdx py scripts/cf1_eval.py --split val        development numbers (any time)
  cdx py scripts/cf1_eval.py --freeze           freeze record (all CF1 arms complete; model hashes)
  cdx py scripts/cf1_eval.py --split test       ONCE, after --freeze; "disclosed split, secondary"

Integer models are rebuilt as scripts/final_eval.py does (QAT: qat.pt + saved scales, checked against the run's
val_qat_int; PTQ w8a8 on the first N_CAL train images). Within CF1: paired by seed (5-9). Against the frozen
Stage 1-2 arms (seeds 0-4, EuroSAT MS global_max): Welch 95 % CI (different model families, seeds do not pair).
-> 06_Results/statistics/cf1_<split>.json, 06_Results/tables/cf1_<split>.md
"""
import argparse
import hashlib
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path

import torch

SATX = Path(os.environ["SATX_ROOT"])
CD = SATX / "10_Spectral_CoDesign"
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "scripts"))
DS = "eurosat_ms_perband_mse6_b6"
SEEDS = [5, 6, 7, 8, 9]
X = {"A": ("resnet8_f16_stfsvd8_mse6b6", None), "B": ("resnet8_f16_stfsvd8_mse6b6", "w4a6"),
     "C": ("resnet8_f16_stfsvd8_mse6b6", "w6a6_hq0.80"),
     "D": ("resnet8_f24_spatial0.305_m8_stfsvd8_mse6b6", "w4a6"),
     "Et": ("resnet8_f24_Ls8.s8.f16.s16.s40.s32_stfsvd8_mse6b6", "w4a6"),
     "E": ("resnet8_f24_Ls8.s16.s16.s16.f24.s16_stfsvd8_mse6b6", "w4a6"),
     "A'": ("resnet8_f16_stdense_mse6b6", None), "B'": ("resnet8_f16_stdense_mse6b6", "w4a6"),
     "E'": ("resnet8_f24_Ls8.s16.s16.s16.f24.s16_stdense_mse6b6", "w4a6")}
PAIRS = [("E", "C"), ("E", "D"), ("E", "Et"), ("D", "B"), ("C", "A"), ("E'", "B'"), ("E", "E'"), ("B", "B'")]
FROZEN = {"A": "A", "B": "B", "C": "C", "D": "D", "Et": "Et", "E": "E", "A'": "A", "B'": "B", "E'": "E"}


def tq(p, df):
    try:
        from scipy.stats import t
        return float(t.ppf(p, df))
    except ImportError:  # Cornish-Fisher style approximation (|error| < 0.01 for df >= 3)
        z = {0.975: 1.959964, 0.95: 1.644854}[p]
        return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def welch(a, b):
    ma, mb, va, vb = st.mean(a), st.mean(b), st.variance(a), st.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    df = se ** 4 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    h = tq(0.975, df) * se
    return {"mean": ma - mb, "ci95": [ma - mb - h, ma - mb + h], "df": df}


def model_file(run, k, qat):
    if qat:
        return CD / "04_Experiments/EuroSAT_Multispectral/pipeline/runs/qat" / f"{run}_s{k}_{qat}" / "qat.pt"
    return CD / "05_Checkpoints/EuroSAT_Multispectral/pipeline/runs" / f"{run}_s{k}" / "final.pt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    freeze = CD / "06_Results" / "cf1_FREEZE.json"
    if a.freeze:
        missing = [f"{arm}:{k}" for arm, (r, q) in X.items() for k in SEEDS if not model_file(r, k, q).exists()]
        if missing:
            raise SystemExit(f"cannot freeze, missing {missing}")
        h = hashlib.sha256()
        for arm, (r, q) in sorted(X.items()):
            for k in SEEDS:
                h.update(model_file(r, k, q).read_bytes())
        freeze.write_text(json.dumps({"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                      "dataset": DS, "arms": X, "seeds": SEEDS, "models_sha256": h.hexdigest()}, indent=1))
        print("frozen ->", freeze)
        return 0
    stats_p = CD / "06_Results/statistics" / f"cf1_{a.split}.json"
    if a.split == "test":
        if not freeze.exists():
            raise SystemExit("test locked: run --freeze first")
        if stats_p.exists():
            raise SystemExit("CF1 test already evaluated once; not rerun")
    from final_eval import integer_model, metrics, paired
    from integer_reference.orig_pipeline import install
    install(DS)
    from dataloaders.eurosat import info, load
    from flow.quant import N_CAL, accuracy, int_forward
    data = load(DS, "cuda" if torch.cuda.is_available() else "cpu")
    x_cal = data["train"][0][:N_CAL]
    x, y = data[a.split]
    k_cls = info(DS)["classes"]
    per = {}
    for arm, (run, qat) in X.items():
        for k in SEEDS:
            q, reported, _ = integer_model(DS, f"{run}_s{k}", qat, x_cal)
            if reported is not None and accuracy(lambda xb: int_forward(q, xb), *data["val"]) != reported:
                raise SystemExit(f"{arm} seed {k}: rebuilt val differs from the reported val_qat_int")
            with torch.no_grad():
                pred = torch.cat([int_forward(q, x[i:i + 500]).argmax(1) for i in range(0, len(x), 500)]).cpu().numpy()
            per.setdefault(arm, {})[k] = metrics(pred, y.cpu().numpy(), k_cls)
            print(f"{arm} seed {k}: top1 {100 * per[arm][k]['top1']:.2f}", flush=True)
    t1 = {arm: {k: 100 * m["top1"] for k, m in v.items()} for arm, v in per.items()}
    mf = {arm: {k: 100 * m["macro_f1"] for k, m in v.items()} for arm, v in per.items()}
    comps = {f"{x_}-{y_}": {"top1": paired(t1[x_], t1[y_]), "macro_f1": paired(mf[x_], mf[y_])} for x_, y_ in PAIRS}
    frozen = json.loads((SATX / "06_Results/statistics" / f"eurosat_ms_global_max_{a.split}.json").read_text())["per_seed"]
    vs_frozen = {}
    for arm, fa in FROZEN.items():
        fz = [100 * m["top1"] for m in frozen[fa].values()]
        vs_frozen[arm] = {"frozen_arm": fa, "frozen_mean": st.mean(fz), "cf1_mean": st.mean(t1[arm].values()),
                          "welch_top1": welch(list(t1[arm].values()), fz)}
    summary = {arm: {"top1_mean": st.mean(t1[arm].values()), "top1_sd": st.stdev(t1[arm].values()),
                     "macro_f1_mean": st.mean(mf[arm].values())} for arm in X}
    out = {"dataset": DS, "split": a.split, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "label": "development (selected on this split)" if a.split == "val" else "disclosed split, secondary",
           "summary": summary, "comparisons": comps, "vs_frozen": vs_frozen, "per_seed": per}
    stats_p.parent.mkdir(parents=True, exist_ok=True)
    stats_p.write_text(json.dumps(out, indent=1))
    L = [f"# CF1 ({a.split}: {out['label']}), integer models, seeds 5-9", "",
         "| Arm | Top-1 % | Macro-F1 % | Frozen counterpart | Δ vs frozen (Welch 95 % CI) |", "|---|---|---|---|---|"]
    for arm in X:
        s, v = summary[arm], vs_frozen[arm]
        w = v["welch_top1"]
        L.append(f"| {arm} | {s['top1_mean']:.2f} ± {s['top1_sd']:.2f} | {s['macro_f1_mean']:.2f} | {v['frozen_arm']} "
                 f"{v['frozen_mean']:.2f} | {w['mean']:+.2f} [{w['ci95'][0]:+.2f}, {w['ci95'][1]:+.2f}] |")
    L += ["", "| Comparison (paired, seeds 5-9) | Mean Δ top-1 | 95 % CI | Reading |", "|---|---|---|---|"]
    for c, v in comps.items():
        t = v["top1"]
        L.append(f"| {c} | {t['mean']:+.2f} | [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}] | {t['wording']} |")
    (CD / "06_Results/tables" / f"cf1_{a.split}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
