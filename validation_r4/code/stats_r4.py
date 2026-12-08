"""
R4 E7 / E9 / E10 statistics on Dioni val (protocol 03). Every registered method is computed and reported for every
registered contrast; none is selected afterwards.

Cells (Dioni val OA over all val anchors, i.e. the 12 Dioni classes):
  seeds 5-9 (R4P matrix): ORIG predictions 06_Results/raw/hyrank_preds/confirm/K<i>_s<k>.npz (int_pred / float_pred)
                          + R4 predictions results/ml/preds/<cfg>_s<k>.npz
  seeds 10-12 (POST):     ORIG predictions 06_Results/raw/hyrank_preds/sc/S<ii>_s<k>.npz
Methods per paired contrast (a - b, points): (i) paired t 95 % CI over seeds, (ii) exact sign-flip p over seeds,
(iii) polygon-cluster bootstrap with seeds fixed (default_rng(2026)), (iv) two-level bootstrap seeds x polygons
(default_rng(5)), (v) cluster bootstrap over the Dioni validation blocks (default_rng(2026)); 10,000 replicates.
"Established" = (i) and (iv) exclude 0. Holm over (i) p-values within each family.
-> results/ml/stats_r4.json, results/ml/stats_r4.md
"""
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

R4 = Path(os.environ["R4_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
sys.path[:0] = [str(V3 / "02_Software"), str(V3 / "scripts")]
import hyrank  # noqa: E402

PRED = V3 / "06_Results/raw/hyrank_preds"
NEW = R4 / "results/ml/preds"
NB = 10_000
S_CONF, S_SC = [5, 6, 7, 8, 9], [10, 11, 12]
# seeds 5-9 cells: (source, file stem, key)
C59 = {("F", "dense", "fp32"): ("orig", "confirm/K2", "float_pred"), ("F", "dense", "w8a8"): ("orig", "confirm/K1", "int_pred"),
       ("F", "dense", "w4a6"): ("orig", "confirm/K2", "int_pred"),
       ("F", "fsvd8", "fp32"): ("orig", "confirm/K8", "float_pred"), ("F", "fsvd8", "w4a6"): ("orig", "confirm/K8", "int_pred"),
       ("F", "pw16", "fp32"): ("new", "F_pw16", "float_pred"), ("F", "pw16", "w4a6"): ("new", "F_pw16", "int_pred"),
       ("Xp", "dense", "fp32"): ("new", "Xp_dense", "float_pred"), ("Xp", "dense", "w4a6"): ("new", "Xp_dense", "int_pred"),
       ("Xp", "fsvd8", "fp32"): ("orig", "confirm/K5", "float_pred"), ("Xp", "fsvd8", "w4a6"): ("orig", "confirm/K5", "int_pred"),
       ("Xp", "pw16", "fp32"): ("orig", "confirm/K6", "float_pred"), ("Xp", "pw16", "w4a6"): ("orig", "confirm/K6", "int_pred"),
       ("NF", "dense", "fp32"): ("new", "NF_dense", "float_pred"), ("NF", "fsvd8", "fp32"): ("new", "NF_fsvd8", "float_pred"),
       ("NF", "pw16", "fp32"): ("new", "NF_pw16", "float_pred")}
SCMAP = {("F", "dense"): "S01", ("F", "fsvd8"): "S03", ("F", "pw16"): "S05", ("Xp", "dense"): "S07", ("Xp", "fsvd8"): "S09",
         ("Xp", "pw16"): "S11"}
C1012 = {**{(v, s, "fp32"): ("orig", f"sc/{sid}", "float_pred") for (v, s), sid in SCMAP.items()},
         **{(v, s, "w4a6"): ("orig", f"sc/{sid}", "int_pred") for (v, s), sid in SCMAP.items()}}
STEMS = ("dense", "fsvd8", "pw16")


def contrasts():
    c = []
    q = [(("F", "dense", "w8a8"), ("F", "dense", "fp32"))] + [(("F", s, "w4a6"), ("F", s, "fp32")) for s in STEMS]
    c += [("quantization (INT - FP32-code, F input)", a, b) for a, b in q]
    c += [("input quantization (FP32-code F - FP32-native F)", ("F", s, "fp32"), ("NF", s, "fp32")) for s in STEMS]
    for v in ("F", "Xp"):
        for p in ("w4a6", "fp32"):
            c += [(f"stem within input {v} at {p}", (v, s, p), (v, "dense", p)) for s in ("fsvd8", "pw16")]
    c += [("input within stem (X' - F) at w4a6", ("Xp", s, "w4a6"), ("F", s, "w4a6")) for s in STEMS]
    return c


def load_cells(cmap, seeds):
    out = {}
    for cell, (src, stem, key) in cmap.items():
        for k in seeds:
            f = (PRED / f"{stem}_s{k}.npz") if src == "orig" else (NEW / f"{stem}_s{k}.npz")
            if f.exists():
                z = np.load(f)
                if key in z:
                    out.setdefault(cell, {})[k] = z[key].astype(np.int64)
    return out


def polygon_ids():
    from hyrank_eval import polygons_val
    return polygons_val()


def tcrit(df):
    from scipy.stats import t
    return float(t.ppf(0.975, df))


def analyse(cells, seeds, y, groups, blocks, rng_seed_poly=2026, rng_two=5):
    correct = {c: {k: (p == y).astype(np.float64) for k, p in d.items()} for c, d in cells.items()}
    gid = np.unique(groups, return_inverse=True)[1]
    G = gid.max() + 1
    n_g = np.bincount(gid, minlength=G).astype(float)
    bid = np.unique(blocks, return_inverse=True)[1]
    B = bid.max() + 1
    n_b = np.bincount(bid, minlength=B).astype(float)

    def per_group(c, k, idx, M):
        return np.bincount(idx, weights=correct[c][k], minlength=M)
    rng_p = np.random.default_rng(rng_seed_poly)
    Wp = rng_p.multinomial(G, [1 / G] * G, size=NB).astype(float)       # polygon weights, seeds fixed
    rng_b = np.random.default_rng(rng_seed_poly)
    Wb = rng_b.multinomial(B, [1 / B] * B, size=NB).astype(float)       # validation-block weights
    rng_t = np.random.default_rng(rng_two)
    S = len(seeds)
    seed_draw = rng_t.integers(0, S, size=(NB, S))
    Wt = rng_t.multinomial(G, [1 / G] * G, size=NB).astype(float)
    res = []
    for fam, a, b in contrasts():
        if a not in correct or b not in correct:
            res.append({"family": fam, "a": a, "b": b, "status": "missing cells"})
            continue
        ks = [k for k in seeds if k in correct[a] and k in correct[b]]
        if len(ks) < 2:
            res.append({"family": fam, "a": a, "b": b, "status": f"seeds available {ks}"})
            continue
        oa = {c: {k: correct[c][k].mean() * 100 for k in ks} for c in (a, b)}
        d = np.array([oa[a][k] - oa[b][k] for k in ks])
        n = len(d)
        mean, sd = d.mean(), d.std(ddof=1)
        hw = tcrit(n - 1) * sd / math.sqrt(n)
        from scipy.stats import t as tdist
        p_t = float(2 * tdist.sf(abs(mean) / (sd / math.sqrt(n)), n - 1)) if sd > 0 else (0.0 if mean != 0 else 1.0)
        flips = [abs(np.mean(d * np.array(sg))) for sg in itertools.product((1, -1), repeat=n)]
        p_flip = float(np.mean([f >= abs(mean) - 1e-12 for f in flips]))
        # (iii) polygons, seeds fixed: seed-mean OA difference
        ga = np.mean([per_group(a, k, gid, G) for k in ks], 0)
        gb = np.mean([per_group(b, k, gid, G) for k in ks], 0)
        bp = 100 * (Wp @ ga - Wp @ gb) / (Wp @ n_g)
        # (v) validation blocks, seeds fixed
        ba = np.mean([per_group(a, k, bid, B) for k in ks], 0)
        bb = np.mean([per_group(b, k, bid, B) for k in ks], 0)
        bbk = 100 * (Wb @ ba - Wb @ bb) / (Wb @ n_b)
        # (iv) two-level: seeds resampled (indices into ks) x polygons
        A = np.array([per_group(a, k, gid, G) for k in ks])
        Bm = np.array([per_group(b, k, gid, G) for k in ks])
        sd_idx = seed_draw[:, :n] % n
        num = np.einsum("rs,rsg->rg", np.ones((NB, n)), (A - Bm)[sd_idx]) / n
        two = 100 * np.einsum("rg,rg->r", Wt, num) / (Wt @ n_g)
        pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        p_two = float(min(1.0, 2 * min((two <= 0).mean(), (two >= 0).mean())))
        r = {"family": fam, "a": "/".join(a), "b": "/".join(b), "seeds": ks, "oa_a": [oa[a][k] for k in ks],
             "oa_b": [oa[b][k] for k in ks], "diff_per_seed": d.tolist(), "mean": float(mean), "sd": float(sd),
             "t_ci95": [float(mean - hw), float(mean + hw)], "p_t": p_t, "p_signflip_exact": p_flip,
             "polygon_boot_ci95": pct(bp), "two_level_boot_ci95": pct(two), "p_two_level": p_two,
             "valblock_boot_ci95": pct(bbk)}
        r["established"] = (r["t_ci95"][0] > 0 or r["t_ci95"][1] < 0) and (r["two_level_boot_ci95"][0] > 0 or r["two_level_boot_ci95"][1] < 0)
        res.append(r)
    fams = {}
    for i, r in enumerate(res):
        if "p_t" in r:
            fams.setdefault(r["family"].split(" (")[0].split(" within")[0] + (" within" if " within" in r["family"] else ""), []).append(i)
    for fam, idx in fams.items():
        order = sorted(idx, key=lambda i: res[i]["p_t"])
        m, prev = len(order), 0.0
        for j, i in enumerate(order):
            prev = max(prev, min(1.0, (m - j) * res[i]["p_t"]))
            res[i]["p_holm"] = prev
            res[i]["holm_family"] = fam
    return res


def main():
    y = np.load(hyrank.C / "val_y.npy").astype(np.int64)
    yx = np.load(hyrank.C / "val_yx.npy")
    split = json.loads((hyrank.C / "split.json").read_text())
    blocks = yx[:, 1] // split["block_cols"]
    poly = polygon_ids()
    out = {"n_val": int(len(y)), "n_polygons": int(len(np.unique(poly))), "n_val_blocks": int(len(np.unique(blocks))),
           "replicates": NB}
    c59 = load_cells(C59, S_CONF)
    c1012 = load_cells(C1012, S_SC)
    out["cells_5_9"] = {"/".join(c): {k: float((p == y).mean() * 100) for k, p in d.items()} for c, d in c59.items()}
    out["cells_10_12"] = {"/".join(c): {k: float((p == y).mean() * 100) for k, p in d.items()} for c, d in c1012.items()}
    out["contrasts_5_9_R4P"] = analyse(c59, S_CONF, y, poly, blocks)
    out["contrasts_10_12_POST"] = analyse(c1012, S_SC, y, poly, blocks)
    for lab, cells in (("5_9", c59), ("10_12", c1012)):
        inter = {}
        for p in ("w4a6", "fp32"):
            for s in ("fsvd8", "pw16"):
                need = [("Xp", s, p), ("Xp", "dense", p), ("F", s, p), ("F", "dense", p)]
                if all(c in cells for c in need):
                    ks = sorted(set.intersection(*[set(cells[c]) for c in need]))
                    v = [((cells[need[0]][k] == y).mean() - (cells[need[1]][k] == y).mean() - (cells[need[2]][k] == y).mean()
                          + (cells[need[3]][k] == y).mean()) * 100 for k in ks]
                    inter[f"{s}_vs_dense_{p}"] = {"seeds": ks, "per_seed": v, "mean": float(np.mean(v)),
                                                  "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
        out[f"interaction_{lab}"] = inter
    (R4 / "results/ml/stats_r4.json").write_text(json.dumps(out, indent=1, default=str))
    lines = ["| Seeds | Contrast | a − b mean (pts) | paired-t 95 % | sign-flip p | polygon boot | two-level boot | val-block boot | Holm p | established |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, key in (("5–9", "contrasts_5_9_R4P"), ("10–12", "contrasts_10_12_POST")):
        for r in out[key]:
            if "mean" not in r:
                lines.append(f"| {lab} | {r['family']}: {r['a']} − {r['b']} | {r.get('status')} | | | | | | | |")
                continue
            f = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]"  # noqa: E731
            lines.append(f"| {lab} | {r['family']}: {r['a']} − {r['b']} | {r['mean']:+.2f} | {f(r['t_ci95'])} | "
                         f"{r['p_signflip_exact']:.3f} | {f(r['polygon_boot_ci95'])} | {f(r['two_level_boot_ci95'])} | "
                         f"{f(r['valblock_boot_ci95'])} | {r.get('p_holm', float('nan')):.3f} | {'yes' if r['established'] else 'no'} |")
    (R4 / "results/ml/stats_r4.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
