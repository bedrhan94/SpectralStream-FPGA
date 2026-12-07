"""
HyRANK evaluation on Dioni VAL (01_Protocols/HYRANK_PROTOCOL.md v1 §5.2, §5.3, §6). Loukia (sealed) is never read.

  v3x py scripts/hyrank_eval.py --stage dev|confirm --variant F|Xp|R8|P8   one process per dataset (part)
  v3x py scripts/hyrank_eval.py --stage dev --combine        dev table + the mechanical selection rule (§5.2)
  v3x py scripts/hyrank_eval.py --stage confirm --combine    Q1-Q9 statistics (§6)

Integer models are rebuilt (QAT from qat.pt; A = w8a8 PTQ on the first N_CAL train patches) and must reproduce the
accuracy their own job reported, otherwise the script stops. Metrics over the classes present in the reference:
OA, AA (mean recall), macro-F1, per-class F1, Cohen's kappa, confusion; float OA of the same model; predictions are
kept (06_Results/raw/hyrank_preds/<stage>/) for the cluster bootstrap.
Uncertainty (primary): two-level bootstrap, seeds x reference polygons (8-connected equal-label components of the Dioni
reference), 10,000 replicates, default_rng(5), percentile intervals. Secondary: paired t over seeds (final_eval.paired).
-> 06_Results/statistics/hyrank_<stage>_part_<V>.json, hyrank_<stage>.json, hyrank_dev_selection.json,
   06_Results/tables/hyrank_<stage>.md
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

SATX = Path(os.environ["SATX_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "spectral"), str(Path(os.environ["SS_ROOT"]) / "scripts")]
import hyrank_design as HD  # noqa: E402

STATS = V3 / "06_Results/statistics"
TABLES = V3 / "06_Results/tables"
PRED = V3 / "06_Results/raw/hyrank_preds"
MARGIN = 1.0
NBOOT = 10_000


def stage_cfgs(stage):
    if stage == "dev":
        return {f"D{i:02d}": c for i, c in enumerate(HD.DEV, 1)}, "hyd", HD.DEV_SEEDS
    if stage == "sc":  # selector confirmation truth (01_Protocols/SELECTOR_CONFIRMATION_PROTOCOL.md)
        return dict(HD.SC), "hys", HD.SC_SEEDS
    if stage == "scdev":  # development seeds of the CF1 transfer configuration T
        return {"S18": HD.T_CF1}, "hyd", HD.DEV_SEEDS
    return HD.confirm_configs(), "hyc", HD.CONF_SEEDS


def metrics(pred, y, k=14):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, pred), 1)
    present = np.nonzero(cm.sum(1))[0]
    tp = np.diag(cm).astype(float)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    n = cm.sum()
    po = tp.sum() / n
    pe = float((cm.sum(0) * cm.sum(1)).sum()) / n ** 2
    return {"oa": float(po), "aa": float(rec[present].mean()), "macro_f1": float(f1[present].mean()),
            "kappa": float((po - pe) / (1 - pe)), "per_class_f1": {int(c) + 1: float(f1[c]) for c in present},
            "per_class_support": {int(c) + 1: int(cm.sum(1)[c]) for c in present}, "confusion": cm.tolist()}


def evaluate(stage, variant):
    import hyrank_run
    hyrank_run.install()
    import torch
    import hyrank
    from final_eval import integer_model
    from integer_reference.orig_pipeline import install, pipeline_root
    ds = HD.VARS[variant]
    install(ds)
    from flow.quant import N_CAL, int_forward
    cfgs, prefix, seeds = stage_cfgs(stage)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = hyrank.load(ds, dev)
    x_cal = data["train"][0][:N_CAL]
    x, y = data["val"]
    y_np = y.cpu().numpy()
    root = pipeline_root(ds) / "runs"
    qv = root / "analysis/quant_val.json"
    ptq = {r["run"]: r["int"]["w8a8"]["acc"] for r in (json.loads(qv.read_text()) if qv.exists() else [])
           if "w8a8" in r.get("int", {})}
    (PRED / stage).mkdir(parents=True, exist_ok=True)
    per, checks = {}, []
    for name, (v, stem, arm) in cfgs.items():
        if v != variant:
            continue
        arch, qat = HD.ARMS[arm]
        for k in seeds:
            run = HD.float_run(prefix, v, stem, arch, k)
            t0 = time.time()
            q, reported, model = integer_model(ds, run, qat, x_cal)
            if qat is None:
                reported = ptq[run]
            with torch.no_grad():
                ip = torch.cat([int_forward(q, x[i:i + 512]).argmax(1) for i in range(0, len(x), 512)]).cpu().numpy()
                model = model.to(dev).eval()
                fp = torch.cat([model(x[i:i + 512].float()).argmax(1) for i in range(0, len(x), 512)]).cpu().numpy()
            m = metrics(ip, y_np)
            ok = abs(m["oa"] - reported) < 0.5 / len(y_np)
            checks.append({"config": name, "seed": k, "run": run, "reported": reported, "rebuilt": m["oa"], "match": ok})
            if not ok:
                raise SystemExit(f"{name} seed {k}: rebuilt val {m['oa']} != reported {reported}")
            fm = metrics(fp, y_np)
            m.update(float_oa=fm["oa"], float_aa=fm["aa"], float_macro_f1=fm["macro_f1"],
                     float_result_json=json.loads((root / run / "result.json").read_text())["final_val_acc"])
            np.savez_compressed(PRED / stage / f"{name}_s{k}.npz", int_pred=ip.astype(np.uint8),
                                float_pred=fp.astype(np.uint8))
            per.setdefault(name, {})[k] = m
            print(f"{name} {v} {stem} {arm} s{k}: int OA {100 * m['oa']:.2f} AA {100 * m['aa']:.2f} "
                  f"mF1 {100 * m['macro_f1']:.2f} k {m['kappa']:.3f} (float {100 * m['float_oa']:.2f}) "
                  f"{time.time() - t0:.0f}s", flush=True)
    out = {"stage": stage, "dataset": ds, "variant": variant, "n_val": int(len(y_np)),
           "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rebuild_checks": checks, "per_seed": per}
    (STATS / f"hyrank_{stage}_part_{variant}.json").write_text(json.dumps(out, indent=1))


def polygons_val():
    """polygon id (8-connected equal-label component of the Dioni reference) of every val anchor, in load() order"""
    import tifffile
    import hyrank
    gt = tifffile.imread(hyrank.D / "extracted/HyRANK_satellite/TrainingSet/Dioni_GT.tif").astype(np.int64)
    H, W = gt.shape
    comp = np.full((H, W), -1, np.int64)
    nid = 0
    for y0, x0 in zip(*np.nonzero(gt)):
        if comp[y0, x0] >= 0:
            continue
        comp[y0, x0] = nid
        q = deque([(y0, x0)])
        while q:
            a, b = q.popleft()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    u, v = a + da, b + db
                    if 0 <= u < H and 0 <= v < W and comp[u, v] < 0 and gt[u, v] == gt[a, b]:
                        comp[u, v] = nid
                        q.append((u, v))
        nid += 1
    yx = hyrank.load_split_index("val")
    pid = comp[yx[:, 0], yx[:, 1]]
    _, inv = np.unique(pid, return_inverse=True)
    return inv


def load_parts(stage):
    parts = {}
    for v in HD.VARS:
        p = STATS / f"hyrank_{stage}_part_{v}.json"
        if p.exists():
            d = json.loads(p.read_text())
            parts.update(d["per_seed"])
    return {c: {int(k): m for k, m in s.items()} for c, s in parts.items()}


def combine_dev():
    cfgs, _, seeds = stage_cfgs("dev")
    per = load_parts("dev")
    assert set(per) == set(cfgs), sorted(set(cfgs) - set(per))
    mean = lambda c, key: float(np.mean([per[c][k][key] for k in seeds]))  # noqa: E731
    rows = []
    for c, (v, stem, arm) in cfgs.items():
        rows.append({"config": c, "variant": v, "stem": stem, "arm": arm, "oa": mean(c, "oa"), "aa": mean(c, "aa"),
                     "macro_f1": mean(c, "macro_f1"), "kappa": mean(c, "kappa"), "float_oa": mean(c, "float_oa"),
                     "oa_seeds": [per[c][k]["oa"] for k in seeds]})

    def pick(family, ranks):
        cand = [(r, next(x for x in rows if x["variant"] == "Xp" and x["stem"] == f"{family}{r}" and x["arm"] == "B")["oa"])
                for r in ranks]
        best = max(o for _, o in cand)
        return min(r for r, o in cand if o >= best - 0.0025), cand
    rf, cf = pick("fsvd", HD.FSVD_RANKS)
    rp, cp = pick("pw", HD.PW_RANKS)
    sel = {"rule": "best mean integer val OA (seeds 0, 1) under X', ties within 0.25 points -> smaller rank",
           "r_fsvd": rf, "fsvd_candidates": cf, "r_pw": rp, "pw_candidates": cp,
           "applied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sp = STATS / "hyrank_dev_selection.json"
    assert not sp.exists(), "the selection rule is applied once"
    sp.write_text(json.dumps(sel, indent=1))
    (STATS / "hyrank_dev.json").write_text(json.dumps({"rows": rows, "selection": sel, "per_seed": per}, indent=1))
    L = ["# HyRANK development search (Dioni val; seeds 0, 1; protocol v1 §5.2)", "",
         "Integer OA / AA / macro-F1 / kappa: mean of 2 seeds, classes present in the val reference. Float OA = the same "
         "model before quantization. Development evidence only (2 seeds, no confirmatory claim).", "",
         "| Config | Input | Stem | Arm | Int OA | AA | macro-F1 | κ | Float OA | Int − float | Seeds OA |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['config']} | {HD.LABEL[r['variant']]} | {r['stem']} | {r['arm']} | {100 * r['oa']:.2f} | "
                 f"{100 * r['aa']:.2f} | {100 * r['macro_f1']:.2f} | {r['kappa']:.3f} | {100 * r['float_oa']:.2f} | "
                 f"{100 * (r['oa'] - r['float_oa']):+.2f} | {' / '.join(f'{100 * o:.2f}' for o in r['oa_seeds'])} |")
    L += ["", f"**Selection (mechanical):** r_fsvd* = {rf} (candidates {cf}); r_pw* = {rp} (candidates {cp})."]
    (TABLES / "hyrank_dev.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def combine_confirm():
    from final_eval import paired
    cfgs, _, seeds = stage_cfgs("confirm")
    per = load_parts("confirm")
    assert set(per) == set(cfgs), sorted(set(cfgs) - set(per))
    import hyrank
    y = np.load(hyrank.C / "val_y.npy").astype(np.int64)
    poly = polygons_val()
    P = poly.max() + 1
    npoly = np.bincount(poly, minlength=P).astype(float)
    corr = {}
    for c in cfgs:
        for k in seeds:
            ip = np.load(PRED / "confirm" / f"{c}_s{k}.npz")["int_pred"].astype(np.int64)
            corr[c, k] = np.bincount(poly, weights=(ip == y).astype(float), minlength=P)
    rng = np.random.default_rng(5)
    Wp = rng.multinomial(P, np.full(P, 1.0 / P), size=NBOOT).astype(float)  # polygon resampling weights
    Si = rng.integers(0, len(seeds), size=(NBOOT, len(seeds)))  # seed resampling (paired by seed index)
    den = Wp @ npoly

    def boot_oa(c):
        oa = np.stack([(Wp @ corr[c, k]) / den for k in seeds], 1)  # (NBOOT, seeds)
        return np.take_along_axis(oa, Si, 1).mean(1)
    bo = {c: boot_oa(c) for c in cfgs}
    res = []
    for q, a, b, what in HD.COMPARISONS:
        d = 100 * (bo[a] - bo[b])
        obs = 100 * (np.mean([per[a][k]["oa"] for k in seeds]) - np.mean([per[b][k]["oa"] for k in seeds]))
        ci95, ci90 = np.percentile(d, [2.5, 97.5]).tolist(), np.percentile(d, [5, 95]).tolist()
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        t = paired({k: 100 * per[a][k]["oa"] for k in seeds}, {k: 100 * per[b][k]["oa"] for k in seeds})
        res.append({"id": q, "a": a, "b": b, "question": what, "diff_pts": obs, "ci95": ci95, "ci90": ci90, "p_boot": p,
                    "significant": ci95[0] > 0 or ci95[1] < 0, "noninferior_1pt": ci90[0] > -MARGIN,
                    "tost_1pt": ci90[0] > -MARGIN and ci90[1] < MARGIN, "paired_t": t})
    order = sorted(range(len(res)), key=lambda i: res[i]["p_boot"])  # Holm
    m, run_max = len(res), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * res[i]["p_boot"]))
        res[i]["p_holm"] = run_max
    summ = {c: {key: float(np.mean([per[c][k][key] for k in seeds])) for key in ("oa", "aa", "macro_f1", "kappa", "float_oa")}
            for c in cfgs}
    out = {"configs": {c: list(v) for c, v in cfgs.items()}, "seeds": seeds, "n_val": int(len(y)), "polygons": int(P),
           "bootstrap": {"replicates": NBOOT, "rng": 5, "levels": "seeds x reference polygons"}, "summary": summ,
           "comparisons": res, "per_seed": per}
    (STATS / "hyrank_confirm_val.json").write_text(json.dumps(out, indent=1))
    L = ["# HyRANK confirmation on Dioni val (seeds 5-9; protocol v1 §5.3, §6)", "",
         f"{len(y)} val anchors in {P} reference polygons. Mean over 5 seeds; integer models.", "",
         "| Id | Input | Stem | Arm | Int OA | AA | macro-F1 | κ | Float OA |", "|---|---|---|---|---|---|---|---|---|"]
    for c, (v, stem, arm) in cfgs.items():
        s = summ[c]
        L.append(f"| {c} | {HD.LABEL[v]} | {stem} | {arm} | {100 * s['oa']:.2f} | {100 * s['aa']:.2f} | "
                 f"{100 * s['macro_f1']:.2f} | {s['kappa']:.3f} | {100 * s['float_oa']:.2f} |")
    L += ["", "Differences in OA points (first − second); primary intervals from the two-level cluster bootstrap; "
          "readings: significant = 95 % excludes 0, non-inferior = 90 % lower > −1, TOST = 90 % inside ±1.", "",
          "| Q | Comparison | Diff | 95 % | 90 % | p (Holm) | Reading | Seed-t 95 % |", "|---|---|---|---|---|---|---|---|"]
    for r in res:
        rd = ("significant " + ("+" if r["diff_pts"] > 0 else "−") if r["significant"] else "not significant")
        rd += "; non-inferior" if r["noninferior_1pt"] else ""
        rd += "; TOST" if r["tost_1pt"] else ""
        t95 = r["paired_t"].get("ci95")
        L.append(f"| {r['id']} | {r['a']} − {r['b']}: {r['question']} | {r['diff_pts']:+.2f} | "
                 f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | "
                 f"{r['p_boot']:.3f} ({r['p_holm']:.3f}) | {rd} | "
                 + (f"[{t95[0]:+.2f}, {t95[1]:+.2f}]" if t95 else "–") + " |")
    (TABLES / "hyrank_confirm_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dev", "confirm", "sc", "scdev"])
    ap.add_argument("--variant", default="")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.combine:
        (combine_dev if a.stage == "dev" else combine_confirm)()
    else:
        evaluate(a.stage, a.variant)


if __name__ == "__main__":
    main()
