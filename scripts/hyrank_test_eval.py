"""
HyRANK FINAL TEST evaluation on Loukia (01_Protocols/HYRANK_PROTOCOL.md v1 §6, §7;
06_Results/V3_FREEZE_DRAFT/FINAL_TEST_PROTOCOL.md).

Runs only after the owner has approved the freeze package. Loukia is reached only through hyrank.load_sealed_test(),
which refuses unless 06_Results/V3_FREEZE.json exists and SATX_SEALED_EVAL equals its sha256, and logs every attempt in
08_Datasets/HyRANK/sealed/ACCESS_LOG.jsonl. This script's sha256 is recorded in the freeze package before any run.

  v3x py scripts/hyrank_test_eval.py --variant F|Xp|R8      one dataset per process (part)
  v3x py scripts/hyrank_test_eval.py --combine              Q1-Q9 on Loukia, scene-wise generalization

Models: K1-K8 x seeds 5-9 (the confirmation models). Each integer model is rebuilt and must reproduce its recorded
Dioni VAL OA first. Evaluated pixels: the labelled Loukia anchors whose 16 x 16 patch lies inside the image (the
"eligible labelled pixels"; border pixels are excluded, counts from prep_audit). Primary metrics on the eligible
pixels of the 12 classes present in training (labels 6 and 8 excluded from the reference; a prediction of 6 or 8 on
such a pixel counts as an error): OA, AA, macro-F1, kappa, per-class precision / recall / F1 / support, confusion.
Secondary: the same over all 14 classes (AA and macro-F1 then include labels 6 / 8, which no model can learn), and the
predicted labels of the class-6 / class-8 pixels. Uncertainty: two-level bootstrap, seeds x Loukia reference polygons
(8-connected equal-label components of the Loukia reference map), 10,000, default_rng(5); Holm over Q1-Q9.
Outputs go under $SATX_TEST_OUT (default 06_Results; the preflight dry run on VAL uses a scratch directory):
-> statistics/hyrank_test_part_<V>.json, hyrank_test.json, tables/hyrank_test.md, raw/hyrank_test_preds/
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SATX = Path(os.environ["SATX_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path[:0] = [str(Path(os.environ["SS_ROOT"]) / "spectral"), str(Path(os.environ["SS_ROOT"]) / "scripts")]
import hyrank_design as HD  # noqa: E402

OUT = Path(os.environ.get("SATX_TEST_OUT") or V3 / "06_Results")
STATS_IN = V3 / "06_Results/statistics"  # Dioni VAL records (read only)
STATS, TABLES, PRED = OUT / "statistics", OUT / "tables", OUT / "raw/hyrank_test_preds"
UNSEEN = {5, 7}  # class index of HyRANK labels 6 and 8
NBOOT, MARGIN, K = 10_000, 1.0, 14


def full_metrics(pred, y):
    """hyrank_eval.metrics (the VAL definitions: classes present in the reference) plus per-class precision / recall
    and the count of predictions assigned to the unseen labels 6 / 8"""
    import hyrank_eval as HE
    m = HE.metrics(pred, y, K)
    cm = np.asarray(m["confusion"])
    present = np.nonzero(cm.sum(1))[0]
    tp = np.diag(cm).astype(float)
    m["per_class_precision"] = {int(c) + 1: float(tp[c] / cm[:, c].sum()) if cm[:, c].sum() else 0.0 for c in present}
    m["per_class_recall"] = {int(c) + 1: float(tp[c] / cm[c].sum()) for c in present}
    m["predicted_as_unseen"] = {int(c) + 1: int(cm[:, c].sum()) for c in sorted(UNSEEN)}
    m["n"] = int(cm.sum())
    return m


def part(variant):
    import hyrank_run
    hyrank_run.install()
    import torch
    import hyrank
    from final_eval import integer_model
    from integer_reference.orig_pipeline import install
    ds = HD.VARS[variant]
    install(ds)
    from flow.quant import N_CAL, int_forward
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = hyrank.load(ds, dev)
    x_cal = data["train"][0][:N_CAL]
    xv, yv = data["val"]
    conf = json.loads((STATS_IN / f"hyrank_confirm_part_{variant}.json").read_text())["per_seed"]
    models, checks = [], []
    for name, (v, stem, arm) in HD.confirm_configs().items():
        if v != variant:
            continue
        arch, qat = HD.ARMS[arm]
        for k in HD.CONF_SEEDS:
            run = HD.float_run("hyc", v, stem, arch, k)
            q, _, _ = integer_model(ds, run, qat, x_cal)
            with torch.no_grad():
                pv = torch.cat([int_forward(q, xv[i:i + 512]).argmax(1) for i in range(0, len(xv), 512)])
            acc = float((pv == yv).float().mean())
            ok = abs(acc - conf[name][str(k)]["oa"]) <= 0.5 / len(yv)
            checks.append({"config": name, "seed": k, "run": run, "recorded_val": conf[name][str(k)]["oa"],
                           "rebuilt_val": acc, "match": ok})
            if not ok:
                raise SystemExit(f"{name} s{k}: rebuilt VAL {acc} != recorded {conf[name][str(k)]['oa']}")
            models.append((name, k, q))
    xt, yt, yx = hyrank.load_sealed_test(ds, purpose=f"FINAL TEST HyRANK Loukia {variant} (V3_FREEZE approved)",
                                         device=dev)
    yt_np = yt.cpu().numpy()
    seen = ~np.isin(yt_np, list(UNSEEN))
    PRED.mkdir(parents=True, exist_ok=True)
    per = {}
    for name, k, q in models:
        with torch.no_grad():
            pt = torch.cat([int_forward(q, xt[i:i + 512]).argmax(1) for i in range(0, len(xt), 512)]).cpu().numpy()
        m = full_metrics(pt[seen], yt_np[seen])  # primary: 12 classes
        m["all14"] = full_metrics(pt, yt_np)  # secondary
        m["oa_all14"] = m["all14"]["oa"]
        m["unseen_class_predictions"] = {int(c) + 1: {int(p) + 1: int(n) for p, n in zip(*np.unique(pt[yt_np == c],
                                                                                                  return_counts=True))}
                                         for c in sorted(UNSEEN)}
        per.setdefault(name, {})[k] = m
        np.savez_compressed(PRED / f"{name}_s{k}.npz", pred=pt.astype(np.uint8),
                            correct=(pt == yt_np).astype(np.uint8), seen=seen.astype(np.uint8))
    STATS.mkdir(parents=True, exist_ok=True)
    (STATS / f"hyrank_test_part_{variant}.json").write_text(json.dumps(
        {"variant": variant, "dataset": ds, "n_test": int(len(yt_np)), "n_test_seen": int(seen.sum()),
         "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "val_rebuild_checks": checks,
         "per_seed": per}, indent=1))
    # polygon ids for the bootstrap, computed here, after the granted and logged access (combine never reads labels)
    np.save(PRED / "anchors_polygon.npy", loukia_polygons(yx))


def loukia_polygons(yx):
    """polygon ids of the Loukia anchors (8-connected equal-label components of the reference map). Called only by
    part(), after load_sealed_test() has granted (and logged) the access. The preflight dry run substitutes the Dioni
    VAL polygons."""
    import tifffile
    from collections import deque
    import hyrank
    gt = tifffile.imread(hyrank.D / "extracted/HyRANK_satellite/TrainingSet/Loukia_GT.tif").astype(np.int64)
    H, W = gt.shape
    comp = np.full((H, W), -1, np.int64)
    nid = 0
    for y0, x0 in zip(*np.nonzero(gt)):
        if comp[y0, x0] >= 0:
            continue
        comp[y0, x0] = nid
        dq = deque([(y0, x0)])
        while dq:
            a, b = dq.popleft()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    u, w = a + da, b + db
                    if 0 <= u < H and 0 <= w < W and comp[u, w] < 0 and gt[u, w] == gt[a, b]:
                        comp[u, w] = nid
                        dq.append((u, w))
        nid += 1
    _, inv = np.unique(comp[yx[:, 0], yx[:, 1]], return_inverse=True)
    return inv


def combine():
    from final_eval import paired
    cfgs = HD.confirm_configs()
    seeds = HD.CONF_SEEDS
    per, n_test, n_seen = {}, set(), set()
    for v in HD.VARS:
        p = STATS / f"hyrank_test_part_{v}.json"
        if p.exists():
            d = json.loads(p.read_text())
            n_test.add(d["n_test"])
            n_seen.add(d["n_test_seen"])
            per.update({c: {int(k): m for k, m in s.items()} for c, s in d["per_seed"].items()})
    missing = [(c, k) for c in cfgs for k in seeds if k not in per.get(c, {})]
    assert not missing, f"incomplete model coverage: {missing}"
    assert len(n_test) == 1 and len(n_seen) == 1, (n_test, n_seen)
    poly = np.load(PRED / "anchors_polygon.npy")
    P = poly.max() + 1
    corr, seen = {}, None
    for c in cfgs:
        for k in seeds:
            z = np.load(PRED / f"{c}_s{k}.npz")
            s_ = z["seen"].astype(bool)
            assert seen is None or (s_ == seen).all(), "inconsistent eligible-pixel masks"
            seen = s_
            assert len(poly) == len(seen), "polygon ids and predictions differ in length"
            corr[c, k] = np.bincount(poly[seen], weights=z["correct"][seen].astype(float), minlength=P)
    npoly = np.bincount(poly[seen], minlength=P).astype(float)
    rng = np.random.default_rng(5)
    Wp = rng.multinomial(P, np.full(P, 1.0 / P), size=NBOOT).astype(float)
    Si = rng.integers(0, len(seeds), size=(NBOOT, len(seeds)))
    den = Wp @ npoly
    assert (den > 0).all(), "empty bootstrap denominator"
    bo = {c: np.take_along_axis(np.stack([(Wp @ corr[c, k]) / den for k in seeds], 1), Si, 1).mean(1) for c in cfgs}
    val = json.loads((STATS_IN / "hyrank_confirm_val.json").read_text())["summary"]
    res = []
    for qid, a, b, what in HD.COMPARISONS:
        d = 100 * (bo[a] - bo[b])
        obs = 100 * (np.mean([per[a][k]["oa"] for k in seeds]) - np.mean([per[b][k]["oa"] for k in seeds]))
        ci95, ci90 = np.percentile(d, [2.5, 97.5]).tolist(), np.percentile(d, [5, 95]).tolist()
        res.append({"id": qid, "a": a, "b": b, "question": what, "diff_pts": obs, "ci95": ci95, "ci90": ci90,
                    "p_boot": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                    "significant": ci95[0] > 0 or ci95[1] < 0, "noninferior_1pt": ci90[0] > -MARGIN,
                    "tost_1pt": ci90[0] > -MARGIN and ci90[1] < MARGIN,
                    "paired_t": paired({k: 100 * per[a][k]["oa"] for k in seeds}, {k: 100 * per[b][k]["oa"] for k in seeds})})
    order = sorted(range(len(res)), key=lambda i: res[i]["p_boot"])
    run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(res) - rank) * res[i]["p_boot"]))
        res[i]["p_holm"] = run_max
    mean = lambda c, f: float(np.mean([f(per[c][k]) for k in seeds]))  # noqa: E731
    summ = {}
    for c in cfgs:
        s = {key: mean(c, lambda m: m[key]) for key in ("oa", "aa", "macro_f1", "kappa")}
        s.update({f"{key}_all14": mean(c, lambda m: m["all14"][key]) for key in ("oa", "aa", "macro_f1", "kappa")})
        s["scene_generalization_pts"] = 100 * (s["oa"] - val[c]["oa"])
        s["scene_generalization_aa_pts"] = 100 * (s["aa"] - val[c]["aa"])
        s["scene_generalization_macro_f1_pts"] = 100 * (s["macro_f1"] - val[c]["macro_f1"])
        cls = sorted(per[c][seeds[0]]["per_class_f1"], key=int)
        for key in ("per_class_f1", "per_class_precision", "per_class_recall"):
            s[key] = {cl: mean(c, lambda m: m[key][cl]) for cl in cls}
        s["per_class_support"] = per[c][seeds[0]]["per_class_support"]
        s["predicted_as_unseen_mean"] = {u: mean(c, lambda m: m["predicted_as_unseen"][u]) for u in ("6", "8")}
        s["confusion_sum_over_seeds"] = np.sum([per[c][k]["confusion"] for k in seeds], 0).tolist()
        s["unseen_pixels_predicted_as"] = {u: {} for u in ("6", "8")}
        for k in seeds:
            for u, dist in per[c][k]["unseen_class_predictions"].items():
                for p_, n in dist.items():
                    s["unseen_pixels_predicted_as"][u][p_] = s["unseen_pixels_predicted_as"][u].get(p_, 0) + n / len(seeds)
        summ[c] = s
    pa = json.loads((V3 / "08_Datasets/HyRANK/prep_audit.json").read_text())["support"]
    coverage = {"scene": "Loukia 249 x 945 px", "labelled_px_by_class": None,
                "eligible_anchors": n_test.pop(), "eligible_anchors_12_classes": n_seen.pop(),
                "eligible_by_class": pa["test_loukia"], "excluded_border_by_class": pa["test_lost_to_border"],
                "polygons": int(P), "polygons_with_eligible_12class_pixels": int((npoly > 0).sum())}
    coverage["labelled_px_by_class"] = {c: pa["test_loukia"].get(c, 0) + pa["test_lost_to_border"].get(c, 0)
                                        for c in sorted(set(pa["test_loukia"]) | set(pa["test_lost_to_border"]), key=int)}
    STATS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (STATS / "hyrank_test.json").write_text(json.dumps({"coverage": coverage, "summary": summ, "comparisons": res,
                                                        "per_seed": per}, indent=1))
    nl = sum(coverage["labelled_px_by_class"].values())
    nb = sum(pa["test_lost_to_border"].values())
    L = ["# HyRANK FINAL TEST: Loukia (one held-out cross-scene test; seeds 5–9; integer models)", "",
         f"Evaluated pixels: {coverage['eligible_anchors']:,} eligible labelled anchors (16 × 16 patch inside the image) "
         f"of {nl:,} labelled pixels; {nb:,} labelled border pixels excluded. Primary: the "
         f"{coverage['eligible_anchors_12_classes']:,} eligible pixels of the 12 classes present in training (labels 6 "
         "and 8 excluded from the reference; predictions of 6 / 8 count as errors). The unlabelled pixels of the scene "
         "are not evaluated.", "",
         "| Id | Config | OA | AA | macro-F1 | κ | OA (14) | AA (14) | macro-F1 (14) | Dioni val OA | Loukia − Dioni (pts) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, (v, stem, arm) in cfgs.items():
        s = summ[c]
        L.append(f"| {c} | {HD.LABEL[v]}-{stem}-{arm} | {100 * s['oa']:.2f} | {100 * s['aa']:.2f} | "
                 f"{100 * s['macro_f1']:.2f} | {s['kappa']:.3f} | {100 * s['oa_all14']:.2f} | {100 * s['aa_all14']:.2f} | "
                 f"{100 * s['macro_f1_all14']:.2f} | {100 * val[c]['oa']:.2f} | {s['scene_generalization_pts']:+.2f} |")
    L += ["", "Differences in OA points (first − second), 12-class primary; intervals from the two-level seed × polygon "
          "bootstrap; significant = 95 % excludes 0, non-inferior = 90 % lower > −1, TOST = 90 % inside ±1.", "",
          "| Q | Comparison | Diff | 95 % | 90 % | p (Holm) | Reading | Seed-t 95 % |", "|---|---|---|---|---|---|---|---|"]
    for r in res:
        rd = ("significant" if r["significant"] else "not significant") + \
             ("; non-inferior" if r["noninferior_1pt"] else "") + ("; TOST" if r["tost_1pt"] else "")
        pt_ = r["paired_t"]
        L.append(f"| {r['id']} | {r['a']} − {r['b']}: {r['question']} | {r['diff_pts']:+.2f} | "
                 f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | "
                 f"{r['p_boot']:.3f} ({r['p_holm']:.3f}) | {rd} | [{pt_['ci95'][0]:+.2f}, {pt_['ci95'][1]:+.2f}] |")
    cls = sorted(summ[next(iter(cfgs))]["per_class_f1"], key=int)
    L += ["", "Per-class F1 (%, 12-class primary, mean over seeds); support = eligible pixels", "",
          "| Id | " + " | ".join(f"c{c}" for c in cls) + " |", "|---|" + "---|" * len(cls),
          "| support | " + " | ".join(str(summ[next(iter(cfgs))]["per_class_support"][c]) for c in cls) + " |"]
    for c in cfgs:
        L.append(f"| {c} | " + " | ".join(f"{100 * summ[c]['per_class_f1'][cl]:.1f}" for cl in cls) + " |")
    L += ["", "Unseen classes: predicted labels of the class-6 and class-8 pixels (mean count over seeds); predictions "
          "of 6 / 8 on 12-class pixels", "", "| Id | class-6 pixels → | class-8 pixels → | predicted 6 / 8 |",
          "|---|---|---|---|"]
    for c in cfgs:
        s = summ[c]
        f = lambda u: ", ".join(f"{p}: {n:.0f}" for p, n in sorted(s["unseen_pixels_predicted_as"][u].items(),  # noqa: E731
                                                                     key=lambda t: -t[1])[:4])
        L.append(f"| {c} | {f('6')} | {f('8')} | {s['predicted_as_unseen_mean']['6']:.1f} / "
                 f"{s['predicted_as_unseen_mean']['8']:.1f} |")
    L += ["", "Excluded border pixels by class: " + ", ".join(f"{c}: {n}" for c, n in pa["test_lost_to_border"].items())
          + "."]
    (TABLES / "hyrank_test.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    combine() if a.combine else part(a.variant)


if __name__ == "__main__":
    main()
