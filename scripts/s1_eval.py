"""
So2Sat S1 evaluation on VAL (development), as registered in 01_Protocols/SO2SAT_S1_PROTOCOL.md.

  v3x py scripts/s1_eval.py --variants F            one process per dataset (install() allows one dataset per process)
  v3x py scripts/s1_eval.py --variants P8
  v3x py scripts/s1_eval.py --variants Xp X         X' and X share so2sat_perband_mse6_b6
  v3x py scripts/s1_eval.py --combine               paired statistics and tables from the three parts

Integer models are rebuilt as scripts/final_eval.py does: QAT from qat.pt and the saved scales, A as w8a8 PTQ on the
first N_CAL train images. Every rebuilt model must reproduce the accuracy its own job reported (QAT val_qat_int, PTQ
quant_val.json), otherwise the script stops. The test split is never touched (so2sat.load serves TRAIN / VAL only).
-> 06_Results/statistics/s1_val_part_<variants>.json, s1_val.json; 06_Results/tables/s1_val.md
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
SEEDS = [0, 1, 2, 3, 4]
VAR = {"F": "so2sat_global_max_b8", "P8": "so2sat_perband_mse_b8", "Xp": "so2sat_perband_mse6_b6",
       "X": "so2sat_perband_mse6_b6"}
ARMS = {"A": ("f16", None), "B": ("f16", "w4a6"), "C": ("f16", "w6a6_hq0.80"), "D": ("f24u", "w4a6"),
        "Et": ("f24t", "w4a6"), "E": ("f24e", "w4a6")}
WITHIN = [("E", "C"), ("E", "D"), ("E", "Et"), ("D", "B"), ("C", "A")]
ACROSS = [("P8", "F"), ("Xp", "F"), ("X", "Xp"), ("X", "P8")]
LABEL = {"F": "F", "P8": "P8", "Xp": "X′", "X": "X"}


def evaluate(variants):
    import numpy as np
    import torch
    ds = {VAR[v] for v in variants}
    assert len(ds) == 1, "one dataset per process"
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
    k_cls = info(ds)["classes"]
    root = pipeline_root(ds) / "runs"
    ptq = {r["run"]: r["int"]["w8a8"]["acc"] for r in json.loads((root / "analysis/quant_val.json").read_text())
           if "w8a8" in r.get("int", {})}
    per, checks = {}, []
    for v in variants:
        for arm, (arch, qat) in ARMS.items():
            for k in SEEDS:
                run = f"s1_{v}_{arch}_s{k}"
                t0 = time.time()
                q, reported, _ = integer_model(ds, run, qat, x_cal)
                if qat is None:
                    reported = ptq[run]
                with torch.no_grad():
                    pred = torch.cat([int_forward(q, x[i:i + 1000]).argmax(1)
                                      for i in range(0, len(x), 1000)]).cpu().numpy()
                m = metrics(pred, y_np, k_cls)
                ok = abs(m["top1"] - reported) < 0.5 / len(y_np)
                checks.append({"variant": v, "arm": arm, "seed": k, "run": run, "reported": reported,
                               "rebuilt": m["top1"], "match": ok})
                if not ok:
                    raise SystemExit(f"{v} {arm} seed {k}: rebuilt val {m['top1']} != reported {reported}")
                fl = json.loads((root / run / "result.json").read_text())["final_val_acc"]
                m["float_val"] = fl
                per.setdefault(v, {}).setdefault(arm, {})[k] = m
                print(f"{v} {arm} s{k}: int top1 {100 * m['top1']:.2f} macroF1 {100 * m['macro_f1']:.2f} "
                      f"(float {100 * fl:.2f}) {time.time() - t0:.0f}s", flush=True)
    out = {"dataset": ds, "variants": variants, "split": "val", "n_val": int(len(y_np)),
           "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rebuild_checks": checks,
           "per_seed": per}
    STATS.mkdir(parents=True, exist_ok=True)
    (STATS / f"s1_val_part_{'_'.join(variants)}.json").write_text(json.dumps(out, indent=1))


def combine():
    from final_eval import paired
    per, n_val, checks = {}, None, []
    for part in ("F", "P8", "Xp_X"):
        d = json.loads((STATS / f"s1_val_part_{part}.json").read_text())
        per.update(d["per_seed"])
        n_val = d["n_val"]
        checks += d["rebuild_checks"]
    pts = lambda key: {v: {a: {int(k): 100 * m[key] for k, m in s.items()} for a, s in arms.items()}  # noqa: E731
                       for v, arms in per.items()}
    t1, mf, fl = pts("top1"), pts("macro_f1"), pts("float_val")

    def comp(a, b):
        r = {"top1": paired(a[0], b[0]), "macro_f1": paired(a[1], b[1])}
        for key in ("top1", "macro_f1"):
            c = r[key]
            c["significant_95"] = c["ci95"][0] > 0 or c["ci95"][1] < 0
        return r

    within = {v: {f"{x}-{y}": comp((t1[v][x], mf[v][x]), (t1[v][y], mf[v][y])) for x, y in WITHIN} for v in VAR}
    across = {arm: {f"{x}-{y}": comp((t1[x][arm], mf[x][arm]), (t1[y][arm], mf[y][arm])) for x, y in ACROSS}
              for arm in ARMS}
    summ = {v: {a: {"top1_mean": st.mean(t1[v][a].values()), "top1_sd": st.stdev(t1[v][a].values()),
                    "macro_f1_mean": st.mean(mf[v][a].values()), "macro_f1_sd": st.stdev(mf[v][a].values()),
                    "float_mean": st.mean(fl[v][a].values())} for a in ARMS} for v in VAR}
    out = {"split": "val", "label": "development (So2Sat VAL cities; test sealed)", "n_val": n_val,
           "rebuild_checks_all_match": all(c["match"] for c in checks), "n_models": len(checks),
           "summary": summ, "within_variant": within, "across_variants": across, "per_seed": per}
    (STATS / "s1_val.json").write_text(json.dumps(out, indent=1))

    def row(name, r):
        t, f = r["top1"], r["macro_f1"]
        sig = "yes" if t["significant_95"] else "no"
        return (f"| {name} | {t['mean']:+.2f} | [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}] | "
                f"[{t['ci90'][0]:+.2f}, {t['ci90'][1]:+.2f}] | {sig} | {t['wording']} | {f['mean']:+.2f} "
                f"[{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}] |")

    L = [f"# So2Sat S1 on VAL (development; {n_val:,} images from 10 held-out cities; test sealed)", "",
         f"Integer models: {len(checks)}, all rebuilt and matching their reported accuracy: "
         f"{out['rebuild_checks_all_match']}. Seeds 0–4. Margin 1.0 point.", "",
         "## Integer top-1 / macro-F1 (mean ± sd over 5 seeds)", "",
         "| Arm | " + " | ".join(LABEL[v] for v in VAR) + " |", "|---|" + "---|" * len(VAR)]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(f"{summ[v][a]['top1_mean']:.2f} ± {summ[v][a]['top1_sd']:.2f} / "
                                          f"{summ[v][a]['macro_f1_mean']:.2f}" for v in VAR) + " |")
    L += ["", "Float val of the underlying float models (mean): " + "; ".join(
        f"{LABEL[v]} " + ", ".join(f"{a} {summ[v][a]['float_mean']:.1f}" for a in ("A", "D", "Et", "E")) for v in VAR), ""]
    hdr = ["| Comparison | Δ top-1 | 95 % CI | 90 % CI | Significant | Reading | Δ macro-F1 [95 % CI] |",
           "|---|---|---|---|---|---|---|"]
    L += ["## Across variants, same arm (paired by seed): input calibration, packing, stem factorization", ""] + hdr
    for arm in ARMS:
        for c, r in across[arm].items():
            x, y = c.split("-")
            L.append(row(f"{arm}: {LABEL[x]} − {LABEL[y]}", r))
    L += ["", "## Within a variant (paired by seed)", ""] + hdr
    for v in VAR:
        for c, r in within[v].items():
            L.append(row(f"{LABEL[v]}: {c.replace('-', ' − ')}", r))
    L += ["", "Readings: \"non-inferior\" = 90 % CI lower bound > −1; \"equivalent (TOST)\" = 90 % CI inside ±1; "
          "\"significant\" = 95 % CI excludes 0. A CI containing 0 is not read as equivalence."]
    (V3 / "06_Results/tables/s1_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=[])
    p.add_argument("--combine", action="store_true")
    a = p.parse_args()
    if a.combine:
        combine()
    else:
        evaluate(a.variants)
