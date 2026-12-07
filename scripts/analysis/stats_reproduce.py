"""
Reproduction of the recorded HyRANK test statistics from the stored predictions, followed by post-hoc sensitivity
analyses (HyRANK and So2Sat).

Uses only the stored test predictions and the stored statistics of this repository; no model is evaluated and no
dataset file is opened. Every analysis after the reproduction is post hoc (not in the pre-specified protocols) and does
not replace the pre-specified results.

Inputs:
  results/accuracy/hyrank_test_preds/K<i>_s<k>.npz   pred (argmax over the 14 HyRANK labels), correct, seen (12-class mask)
  results/accuracy/hyrank_test_preds/anchors_polygon.npy   reference-polygon id of every eligible Loukia anchor
  results/accuracy/hyrank_test.json, so2sat_test_{s1,tbc}.json
Output: $SS_ANALYSIS_OUT (default $SS_WORK/analysis)/stats_sensitivity.{json,md}. Recorded output:
results/analysis/stats_sensitivity.{json,md}.
Run: source env.sh v3; python scripts/analysis/stats_reproduce.py   (numpy only)
"""
import json
import os
from pathlib import Path

import math

import numpy as np


def _betacf(a, b, x):
    """continued fraction of the regularized incomplete beta function (Numerical Recipes betacf)"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    """two-sided p-value of Student's t: I_{df/(df+t^2)}(df/2, 1/2)"""
    return betainc(df / 2.0, 0.5, df / (df + t * t))

SS = Path(os.environ.get("SS_ROOT") or Path(__file__).resolve().parents[2])
OUT = Path(os.environ.get("SS_ANALYSIS_OUT") or Path(os.environ.get("SS_WORK") or SS / "work") / "analysis")
PRED = SS / "results/accuracy/hyrank_test_preds"
CFGS = [f"K{i}" for i in range(1, 9)]
SEEDS = [5, 6, 7, 8, 9]
NBOOT = 10_000


def bootstrap(corr, npoly, P, rng, seeds_resampled=True, polys_resampled=True):
    """the two-level scheme of scripts/hyrank_test_eval.py combine(): polygon weights ~ Multinomial(P, 1/P) (one draw
    per replicate, shared by all configurations), seeds drawn with replacement (shared), OA of a replicate = mean over
    the drawn seeds of sum_w correct / sum_w n"""
    Wp = rng.multinomial(P, np.full(P, 1.0 / P), size=NBOOT).astype(float) if polys_resampled else np.ones((NBOOT, P))
    Si = rng.integers(0, len(SEEDS), size=(NBOOT, len(SEEDS))) if seeds_resampled else np.tile(np.arange(len(SEEDS)), (NBOOT, 1))
    den = Wp @ npoly
    assert (den > 0).all()
    return {c: np.take_along_axis(np.stack([(Wp @ corr[c, k]) / den for k in SEEDS], 1), Si, 1).mean(1) for c in CFGS}


def p_boot(d):
    """two-sided percentile-bootstrap p-value used by the protocol: 2 min(P(d <= 0), P(d >= 0)), capped at 1"""
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p):
    order = np.argsort(p)
    out, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        run = min(run, p[i] * m / (rank + 1))
        adj[i] = run
    return adj


def ni_tost(ci90, delta):
    return {"ni": ci90[0] > -delta, "tost": ci90[0] > -delta and ci90[1] < delta}


def main():
    assert abs(t_two_sided_p(2.7764451, 4) - 0.05) < 1e-6 and abs(t_two_sided_p(1.0, 4) - 0.37390) < 1e-4
    H = json.loads((SS / "results/accuracy/hyrank_test.json").read_text())
    comps = [(c["id"], c["a"], c["b"]) for c in H["comparisons"]]
    poly = np.load(PRED / "anchors_polygon.npy")
    P = int(poly.max()) + 1
    corr, oa, seen, pred_stats = {}, {}, None, {"max_label_index": 0, "pred_unseen_6_8": 0, "n_pred": 0}
    for c in CFGS:
        for k in SEEDS:
            z = np.load(PRED / f"{c}_s{k}.npz")
            s_ = z["seen"].astype(bool)
            assert seen is None or (s_ == seen).all()
            seen = s_
            corr[c, k] = np.bincount(poly[seen], weights=z["correct"][seen].astype(float), minlength=P)
            oa[c, k] = float(z["correct"][seen].mean())
            pred_stats["max_label_index"] = max(pred_stats["max_label_index"], int(z["pred"].max()))
            pred_stats["pred_unseen_6_8"] += int(np.isin(z["pred"], [5, 7]).sum())
            pred_stats["n_pred"] += int(len(z["pred"]))
            assert not (z["correct"][np.isin(z["pred"], [5, 7]) & seen]).any()
    npoly = np.bincount(poly[seen], minlength=P).astype(float)
    res = {"n_anchors": int(len(poly)), "n_anchors_12class": int(seen.sum()), "n_polygons": P,
           "polygons_with_12class_anchors": int((npoly > 0).sum()), "pred_check": pred_stats}

    # ---- 1. per-seed OA12 and the pre-specified bootstrap, reproduced from the stored predictions
    rec_oa = {c: {int(k): v["oa"] for k, v in s.items()} for c, s in H["per_seed"].items()}
    res["per_seed_oa_max_abs_diff"] = max(abs(oa[c, k] - rec_oa[c][k]) for c in CFGS for k in SEEDS)
    bo = bootstrap(corr, npoly, P, np.random.default_rng(5))
    rep = []
    for (qid, a, b), rc in zip(comps, H["comparisons"]):
        d = 100 * (bo[a] - bo[b])
        ci95 = np.percentile(d, [2.5, 97.5]).tolist()
        ci90 = np.percentile(d, [5, 95]).tolist()
        obs = 100 * (np.mean([oa[a, k] for k in SEEDS]) - np.mean([oa[b, k] for k in SEEDS]))
        rep.append({"id": qid, "diff": obs, "ci95": ci95, "ci90": ci90, "p_boot": p_boot(d),
                    "max_abs_dev_from_record": max(abs(obs - rc["diff_pts"]), *(abs(x - y) for x, y in zip(ci95, rc["ci95"])),
                                                   *(abs(x - y) for x, y in zip(ci90, rc["ci90"])), abs(p_boot(d) - rc["p_boot"]))})
    ph = holm(np.array([r["p_boot"] for r in rep]))
    pb = bh(np.array([r["p_boot"] for r in rep]))
    for r, h_, b_, rc in zip(rep, ph, pb, H["comparisons"]):
        r["p_holm"], r["p_bh"] = float(h_), float(b_)
        r["holm_dev"] = abs(h_ - rc["p_holm"])
        r.update({f"delta_{dl}": ni_tost(r["ci90"], dl) for dl in (0.5, 1.0, 2.0)})
    res["hyrank_reproduction"] = rep

    # ---- 2. POST-HOC: coarser spatial clusters (consecutive polygon ids merged into G groups of similar anchor count)
    def merged(G):
        cum = np.cumsum(npoly) / npoly.sum()
        grp = np.minimum((cum * G).astype(int), G - 1)       # polygon -> super-cluster (raster order of first pixel)
        cg = {(c, k): np.bincount(grp, weights=corr[c, k], minlength=G) for c in CFGS for k in SEEDS}
        ng = np.bincount(grp, weights=npoly, minlength=G)
        keep = ng > 0
        return {key: v[keep] for key, v in cg.items()}, ng[keep], int(keep.sum())

    sens = {}
    for G in (200, 100, 50, 25):
        cg, ng, Ge = merged(G)
        b2 = bootstrap(cg, ng, Ge, np.random.default_rng(5))
        sens[f"clusters_{Ge}"] = {qid: {"ci95": np.percentile(100 * (b2[a] - b2[b]), [2.5, 97.5]).tolist(),
                                        "ci90": np.percentile(100 * (b2[a] - b2[b]), [5, 95]).tolist(),
                                        "p_boot": p_boot(100 * (b2[a] - b2[b]))} for qid, a, b in comps}
    for nm, kw in (("seeds_only", {"polys_resampled": False}), ("polygons_only", {"seeds_resampled": False})):
        b2 = bootstrap(corr, npoly, P, np.random.default_rng(5), **kw)
        sens[nm] = {qid: {"ci95": np.percentile(100 * (b2[a] - b2[b]), [2.5, 97.5]).tolist(),
                          "ci90": np.percentile(100 * (b2[a] - b2[b]), [5, 95]).tolist(),
                          "p_boot": p_boot(100 * (b2[a] - b2[b]))} for qid, a, b in comps}
    for v in sens.values():
        ps = np.array([v[q]["p_boot"] for q, _, _ in comps])
        for q, h_, b_ in zip([q for q, _, _ in comps], holm(ps), bh(ps)):
            v[q]["p_holm"], v[q]["p_bh"] = float(h_), float(b_)
            v[q]["significant_unadj"] = v[q]["ci95"][0] > 0 or v[q]["ci95"][1] < 0
    res["hyrank_posthoc_cluster_sensitivity"] = sens

    # ---- 3. So2Sat: paired seed-t p-values, Holm and BH over all reported comparisons (POST-HOC; protocol: none)
    so = []
    for e in ("s1", "tbc"):
        j = json.loads((SS / f"results/accuracy/so2sat_test_{e}.json").read_text())

        def walk(x, path):
            if isinstance(x, dict):
                if "diffs_pts" in x:
                    d = np.array(x["diffs_pts"], float)
                    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
                    so.append({"family": e, "comparison": path, "n": len(d), "mean": float(d.mean()),
                               "ci95": x["ci95"], "ci90": x["ci90"], "p_t": float(t_two_sided_p(float(t), len(d) - 1)),
                               "sig_recorded": x["ci95"][0] > 0 or x["ci95"][1] < 0,
                               **{f"delta_{dl}": ni_tost(x["ci90"], dl) for dl in (0.5, 1.0, 2.0)}})
                    return
                for k, v in x.items():
                    walk(v, f"{path}/{k}")
        walk(j["within"], "within")
        walk(j["across"], "across")
    ps = np.array([r["p_t"] for r in so])
    for r, h_, b_ in zip(so, holm(ps), bh(ps)):
        r["p_holm"], r["p_bh"] = float(h_), float(b_)
    res["so2sat"] = {"n_comparisons": len(so), "significant_unadjusted": sum(r["sig_recorded"] for r in so),
                     "significant_p_t_lt_05": int((ps < 0.05).sum()),
                     "significant_holm": int(sum(r["p_holm"] < 0.05 for r in so)),
                     "significant_bh": int(sum(r["p_bh"] < 0.05 for r in so)),
                     "ni_by_delta": {dl: sum(r[f"delta_{dl}"]["ni"] for r in so) for dl in (0.5, 1.0, 2.0)},
                     "tost_by_delta": {dl: sum(r[f"delta_{dl}"]["tost"] for r in so) for dl in (0.5, 1.0, 2.0)},
                     "rows": so}
    by_kind = {}
    for kind in ("across", "within"):
        rows = [r for r in so if r["comparison"].startswith(kind)]
        pk = np.array([r["p_t"] for r in rows])
        by_kind[kind] = {"n": len(rows), "significant_unadjusted": sum(r["sig_recorded"] for r in rows),
                         "significant_holm_within_kind": int((holm(pk) < 0.05).sum()),
                         "significant_bh_within_kind": int((bh(pk) < 0.05).sum()),
                         "ni_by_delta": {dl: sum(r[f"delta_{dl}"]["ni"] for r in rows) for dl in (0.5, 1.0, 2.0)},
                         "tost_by_delta": {dl: sum(r[f"delta_{dl}"]["tost"] for r in rows) for dl in (0.5, 1.0, 2.0)}}
    res["so2sat"]["by_kind"] = by_kind
    res["hyrank_ni_by_delta"] = {dl: [r["id"] for r in rep if r[f"delta_{dl}"]["ni"]] for dl in (0.5, 1.0, 2.0)}
    res["hyrank_tost_by_delta"] = {dl: [r["id"] for r in rep if r[f"delta_{dl}"]["tost"]] for dl in (0.5, 1.0, 2.0)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats_sensitivity.json").write_text(json.dumps(res, indent=1))

    L = ["# Test statistics: reproduction and post-hoc sensitivity", "",
         "Generated by `scripts/analysis/stats_reproduce.py` from the stored predictions only. Everything "
         "after section 1 is POST-HOC and does not replace the pre-specified results.", "",
         f"Anchors {res['n_anchors']} (12-class {res['n_anchors_12class']}), polygons {P} "
         f"({res['polygons_with_12class_anchors']} with 12-class anchors). Predicted label indices 0-{pred_stats['max_label_index']} "
         f"(14-way argmax); predictions of labels 6 / 8: {pred_stats['pred_unseen_6_8']} of {pred_stats['n_pred']}.", "",
         "## 1. Reproduction of the pre-specified HyRANK statistics", "",
         f"Per-seed OA12 recomputed from `correct`/`seen`: max abs difference to the record {res['per_seed_oa_max_abs_diff']:.2e}.", "",
         "| Q | diff | 95 % CI | 90 % CI | p_boot | Holm | BH | max dev. from record |", "|---|---|---|---|---|---|---|---|"]
    for r in rep:
        L.append(f"| {r['id']} | {r['diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | "
                 f"{r['p_boot']:.4f} | {r['p_holm']:.3f} | {r['p_bh']:.3f} | {r['max_abs_dev_from_record']:.1e} |")
    L += ["", "## 2. Post-hoc: NI / TOST at other margins (HyRANK, bootstrap 90 % CI)", "",
          f"NI: {res['hyrank_ni_by_delta']}; TOST: {res['hyrank_tost_by_delta']}", "",
          "## 3. Post-hoc: coarser spatial clusters and one-level bootstraps (HyRANK)", "",
          "| Scheme | " + " | ".join(q for q, _, _ in comps) + " |", "|---|" + "---|" * len(comps)]
    L.append("| pre-specified (842 polygons) | " + " | ".join(f"[{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}]" for r in rep) + " |")
    for nm, v in sens.items():
        L.append(f"| {nm} | " + " | ".join(f"[{v[q]['ci95'][0]:+.1f}, {v[q]['ci95'][1]:+.1f}]{'*' if v[q]['significant_unadj'] else ''}"
                                          for q, _, _ in comps) + " |")
    L += ["", "\\* 95 % interval excludes zero.", "",
          "## 4. Post-hoc: So2Sat multiplicity and margins (paired seed-t)", "",
          f"Comparisons {len(so)}; 95 % seed-t interval excludes zero (as recorded): {res['so2sat']['significant_unadjusted']}; "
          f"p_t < 0.05: {res['so2sat']['significant_p_t_lt_05']}; Holm < 0.05: {res['so2sat']['significant_holm']}; "
          f"BH < 0.05: {res['so2sat']['significant_bh']}.",
          f"NI by margin: {res['so2sat']['ni_by_delta']}; TOST by margin: {res['so2sat']['tost_by_delta']}.", "",
          "By kind (Holm / BH applied within each kind): " + "; ".join(f"{k}: {v}" for k, v in by_kind.items()), "",
          "| Family | Comparison | mean | 95 % CI | p_t | Holm | BH |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['family']} | {r['comparison']} | {r['mean']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_t']:.4f} | "
          f"{r['p_holm']:.3f} | {r['p_bh']:.3f} |" for r in sorted(so, key=lambda z: z["p_t"])[:12]]
    (OUT / "stats_sensitivity.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
