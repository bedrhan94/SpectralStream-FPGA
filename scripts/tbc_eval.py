"""
TB1 confirmatory campaign on VAL (01_Protocols/SO2SAT_TB1_PROTOCOL.md, Amendment 1). The test split is never read.

  v3x py scripts/tbc_eval.py --variants F          one process per dataset
  v3x py scripts/tbc_eval.py --variants P8
  v3x py scripts/tbc_eval.py --variants Xp X
  v3x py scripts/tbc_eval.py --variants R8
  v3x py scripts/tbc_eval.py --combine             S1 paired statistics (final_eval.paired), margin 1.0 point

Integer models are rebuilt as in S1 (scripts/s1_eval.py): QAT from qat.pt, A as w8a8 PTQ on the first N_CAL train
images; each must reproduce the accuracy its own job reported, otherwise the script stops.
-> 06_Results/statistics/tbc_val_part_<variants>.json, tbc_val.json; 06_Results/tables/tbc_val.md (S1 files untouched)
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
SEEDS = [5, 6, 7, 8, 9]
VAR = {"F": "so2sat_global_max_b8", "P8": "so2sat_perband_mse_b8", "Xp": "so2sat_perband_mse6_b6",
       "X": "so2sat_perband_mse6_b6", "R8": "so2sat_perband_q9999_b8"}
ARMS = {"A": ("f16", None), "B": ("f16", "w4a6"), "C": ("f16", "w6a6_hq0.80"), "E": ("f24e", "w4a6")}
WITHIN = [("E", "C"), ("C", "A")]
ACROSS = [("P8", "F"), ("Xp", "F"), ("X", "Xp"), ("X", "P8"), ("R8", "F"), ("R8", "P8")]
LABEL = {"F": "F", "P8": "P8", "Xp": "X′", "X": "X", "R8": "R8"}
PARTS = {"F": ["F"], "P8": ["P8"], "Xp_X": ["Xp", "X"], "R8": ["R8"]}


def rules():
    r = json.loads((STATS / "tb1.json").read_text())["rules"]
    variants = ["F", "P8", "Xp", "X"] + (["R8"] if r["R8_in_confirmatory"] else [])
    return int(r["E_star"]), variants


def model(v, arch, k, ef):
    return f"tbc_{v}_{arch}_s{k}_e{ef:03d}"


def evaluate(variants):
    import numpy as np
    import torch
    ef, _ = rules()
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
    is_val = np.load(so2sat.C / "all_train_is_val.npy")
    city = np.load(so2sat.C / "all_train_city.npy")[np.nonzero(is_val)[0]]
    cities = sorted(set(city.tolist()))
    k_cls = info(ds)["classes"]
    root = pipeline_root(ds) / "runs"
    ptq = {r["run"]: r["int"]["w8a8"]["acc"] for r in json.loads((root / "analysis/quant_val.json").read_text())
           if "w8a8" in r.get("int", {})}
    per, checks = {}, []
    for v in variants:
        for arm, (arch, qat) in ARMS.items():
            for k in SEEDS:
                run = model(v, arch, k, ef)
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
                pc = {c: float((pred[city == c] == y_np[city == c]).mean()) for c in cities}
                fl = json.loads((root / run / "result.json").read_text())["final_val_acc"]
                m.update(float_val=fl, city_acc=pc, worst_city=min(pc.values()))
                for kk in ("confusion", "per_class_precision", "per_class_recall"):
                    m.pop(kk, None)
                per.setdefault(v, {}).setdefault(arm, {})[k] = m
                print(f"{v} {arm} s{k}: int top1 {100 * m['top1']:.2f} macroF1 {100 * m['macro_f1']:.2f} "
                      f"worst-city {100 * m['worst_city']:.1f} (float {100 * fl:.2f}) {time.time() - t0:.0f}s", flush=True)
    out = {"dataset": ds, "variants": variants, "split": "val", "n_val": int(len(y_np)), "cities": cities,
           "float_epochs": ef, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rebuild_checks": checks, "per_seed": per}
    (STATS / f"tbc_val_part_{'_'.join(variants)}.json").write_text(json.dumps(out, indent=1))


def combine():
    from final_eval import paired
    ef, variants = rules()
    per, n_val, checks = {}, None, []
    for part, vs in PARTS.items():
        if not set(vs) <= set(variants):
            continue
        p = STATS / f"tbc_val_part_{part}.json"
        if not p.exists():
            raise SystemExit(f"missing {p.name}: the analysis runs only on the complete campaign")
        d = json.loads(p.read_text())
        per.update(d["per_seed"])
        n_val = d["n_val"]
        checks += d["rebuild_checks"]
    pts = lambda key: {v: {a: {int(k): 100 * m[key] for k, m in s.items()} for a, s in arms.items()}  # noqa: E731
                       for v, arms in per.items()}
    t1, mf, fl, wc = pts("top1"), pts("macro_f1"), pts("float_val"), pts("worst_city")

    def comp(a, b):
        r = {"top1": paired(a[0], b[0]), "macro_f1": paired(a[1], b[1])}
        for key in ("top1", "macro_f1"):
            r[key]["significant_95"] = r[key]["ci95"][0] > 0 or r[key]["ci95"][1] < 0
        return r

    within = {v: {f"{x}-{y}": comp((t1[v][x], mf[v][x]), (t1[v][y], mf[v][y])) for x, y in WITHIN} for v in variants}
    across = {arm: {f"{x}-{y}": comp((t1[x][arm], mf[x][arm]), (t1[y][arm], mf[y][arm]))
                    for x, y in ACROSS if x in variants and y in variants} for arm in ARMS}
    summ = {v: {a: {"top1_mean": st.mean(t1[v][a].values()), "top1_sd": st.stdev(t1[v][a].values()),
                    "macro_f1_mean": st.mean(mf[v][a].values()), "macro_f1_sd": st.stdev(mf[v][a].values()),
                    "worst_city_mean": st.mean(wc[v][a].values()), "float_mean": st.mean(fl[v][a].values())}
                for a in ARMS} for v in variants}
    s1 = json.loads((STATS / "s1_val.json").read_text())
    out = {"split": "val", "label": "TB1 confirmatory (So2Sat VAL cities; test sealed)", "n_val": n_val,
           "seeds": SEEDS, "float_epochs": ef, "rebuild_checks_all_match": all(c["match"] for c in checks),
           "n_models": len(checks), "summary": summ, "within_variant": within, "across_variants": across,
           "per_seed": per, "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (STATS / "tbc_val.json").write_text(json.dumps(out, indent=1))

    def row(name, r, s1r=None):
        t, f = r["top1"], r["macro_f1"]
        ref = f"{s1r['top1']['mean']:+.2f} ({s1r['top1']['wording']})" if s1r else "–"
        return (f"| {name} | {t['mean']:+.2f} | [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}] | "
                f"[{t['ci90'][0]:+.2f}, {t['ci90'][1]:+.2f}] | {'yes' if t['significant_95'] else 'no'} | "
                f"{t['wording']} | {f['mean']:+.2f} [{f['ci95'][0]:+.2f}, {f['ci95'][1]:+.2f}] | {ref} |")

    L = [f"# TB1 confirmatory campaign on VAL ({n_val:,} images, 10 held-out cities; test sealed)", "",
         f"Budget from the applied pilot rules: {ef} float + 5 QAT epochs (S1: 5 + 5). Seeds 5–9 (disjoint from the "
         f"pilot). Integer models: {len(checks)}, all rebuilt and matching their reported accuracy: "
         f"{out['rebuild_checks_all_match']}. Margin 1.0 point (unchanged). Reported next to S1, not instead of it.", "",
         "## Integer top-1 / macro-F1 / worst-city (mean ± sd over 5 seeds); S1 top-1 for reference", "",
         "| Arm | " + " | ".join(LABEL[v] for v in variants) + " |", "|---|" + "---|" * len(variants)]
    for a in ARMS:
        cells = []
        for v in variants:
            s = summ[v][a]
            ref = s1["summary"].get(v, {}).get(a)
            cells.append(f"{s['top1_mean']:.2f} ± {s['top1_sd']:.2f} / {s['macro_f1_mean']:.1f} / "
                         f"{s['worst_city_mean']:.1f}" + (f" (S1 {ref['top1_mean']:.2f})" if ref else ""))
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    hdr = ["| Comparison | Δ top-1 | 95 % CI | 90 % CI | Significant | Reading | Δ macro-F1 [95 % CI] | S1 Δ top-1 |",
           "|---|---|---|---|---|---|---|---|"]
    L += ["", "## Across variants, same arm (paired by seed)", ""] + hdr
    for arm in ARMS:
        for c, r in across[arm].items():
            x, y = c.split("-")
            L.append(row(f"{arm}: {LABEL[x]} − {LABEL[y]}", r, s1["across_variants"].get(arm, {}).get(c)))
    L += ["", "## Within a variant (paired by seed)", ""] + hdr
    for v in variants:
        for c, r in within[v].items():
            L.append(row(f"{LABEL[v]}: {c.replace('-', ' − ')}", r, s1["within_variant"].get(v, {}).get(c)))
    L += ["", "Readings as in S1: \"non-inferior\" = 90 % CI lower bound > −1; \"equivalent (TOST)\" = 90 % CI inside ±1; "
          "\"significant\" = 95 % CI excludes 0. A CI containing 0 is not read as equivalence. Arms D and Et were not "
          "rerun; their S1 results stand at the S1 budget."]
    (V3 / "06_Results/tables/tbc_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=[])
    p.add_argument("--combine", action="store_true")
    a = p.parse_args()
    combine() if a.combine else evaluate(a.variants)
