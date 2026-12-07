"""
HyRANK preparation per 01_Protocols/HYRANK_PROTOCOL.md v1 (frozen 2026-12-01T08:22Z; the sha256 is checked below).

  v3x py 02_Software/prepare_hyrank.py

1. sha256 of the 7 extracted TIFFs against meta/extracted_sha256.txt.
2. Dioni train / val blocks by the protocol's rule (§3.2): candidate grids, objective J, exhaustive / random +
   hill-climbing search, footprint rule (a 16 x 16 patch is used only if all its pixels lie in its split's blocks).
3. Loukia = sealed test: anchors + labels -> sealed/ (mode 0400, sha256 recorded); only per-class counts are printed.
4. Leakage checks (§4): footprint disjointness, exact duplicate patches within / across splits, exact duplicate pixel
   spectra Dioni vs Loukia.
5. Input calibration parameters from the TRAIN-region pixels only (§3.3).
-> 08_Datasets/HyRANK/cache/{dioni_x.npy, train_yx.npy, train_y.npy, val_yx.npy, val_y.npy, input_params.json},
   sealed/{loukia_yx.npy, loukia_y.npy}, prep_audit.json
"""
import hashlib
import itertools
import json
import math
import os
import stat
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile

V3 = Path(os.environ["SATX_V3_ROOT"])
SATX = Path(os.environ["SATX_ROOT"])
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "software"))
from preprocessing.ms_input_quant import mse_range  # noqa: E402

D = V3 / "08_Datasets/HyRANK"
X = D / "extracted/HyRANK_satellite"
C = D / "cache"
S = D / "sealed"
PROTO = Path(os.environ["SS_ROOT"]) / "docs/protocols/HYRANK_PROTOCOL.md"  # release layout
PROTO_SHA = "8576205005bbdf5ba6cf677a29d6ea4d258dc4a6d6775caac95b7d492f5306a6"
P, A = 16, 8  # patch rows y - 8 .. y + 7, columns x - 8 .. x + 7
VAL_FRAC = 0.25
GRIDS = [("cols64", 1, 64), ("cols86", 1, 86), ("r2cols86", 2, 86), ("r2cols128", 2, 128)]
N_RANDOM = 300_000
CLASSES_DIONI = [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def anchors(gt):
    """labelled anchors whose 16 x 16 footprint lies inside the image; also the per-class border losses"""
    H, W = gt.shape
    ys, xs = np.nonzero(gt)
    ok = (ys - A >= 0) & (ys + A - 1 < H) & (xs - A >= 0) & (xs + A - 1 < W)
    lost = Counter(gt[ys[~ok], xs[~ok]].tolist())
    return ys[ok], xs[ok], gt[ys[ok], xs[ok]].astype(np.int64), {int(k): v for k, v in sorted(lost.items())}


def block_layout(H, W, nrows, w):
    rh = math.ceil(H / nrows)
    ncols = math.ceil(W / w)
    return rh, ncols, nrows * ncols


def groups(ys, xs, lab, H, W, nrows, w):
    """anchors grouped by (own block, the other blocks their footprint touches, class) -> counts"""
    rh, ncols, nb = block_layout(H, W, nrows, w)
    bid = lambda y, x: (y // rh) * ncols + (x // w)  # noqa: E731
    own = bid(ys, xs)
    touch = np.stack([bid(ys - A, xs - A), bid(ys - A, xs + A - 1), bid(ys + A - 1, xs - A), bid(ys + A - 1, xs + A - 1)], 1)
    key = np.concatenate([own[:, None], touch, lab[:, None]], 1)
    uk, cnt = np.unique(key, axis=0, return_counts=True)
    return uk, cnt, nb


def evaluate(assign, uk, cnt, classes):
    """assign: (B, nb) bool (True = val). Returns J and the per-class train / val counts for each row."""
    own = assign[:, uk[:, 0]]
    valid = np.ones_like(own)
    for j in range(1, 5):
        valid &= assign[:, uk[:, j]] == own
    M = np.zeros((len(uk), len(classes)))
    ci = {c: i for i, c in enumerate(classes)}
    for g, (c, n) in enumerate(zip(uk[:, 5], cnt)):
        M[g, ci[int(c)]] = n
    val = (valid & own).astype(np.float64) @ M
    tr = (valid & ~own).astype(np.float64) @ M
    tot = cnt.sum()
    lost = 1.0 - (val.sum(1) + tr.sum(1)) / tot
    den = tr + val
    f = np.where(den > 0, val / np.maximum(den, 1), 0.0)
    J = np.abs(f - VAL_FRAC).mean(1) + 0.25 * (val < 20).sum(1) + 0.25 * (tr < 50).sum(1) + 0.5 * lost
    return J, tr, val, lost


def search(uk, cnt, nb, rows, seed):
    """exhaustive (1-row grids) or random + 1-block swap hill-climbing (2-row grids); returns sorted candidates"""
    kmax = math.ceil(0.4 * nb)
    cands = []

    def push(subsets):
        A_ = np.zeros((len(subsets), nb), bool)
        for i, s in enumerate(subsets):
            A_[i, list(s)] = True
        J, *_ = evaluate(A_, uk, cnt, CLASSES_DIONI)
        cands.extend((float(j), len(s), tuple(sorted(s))) for j, s in zip(J, subsets))

    if rows == 1:
        for k in range(2, kmax + 1):
            it = itertools.combinations(range(nb), k)
            while True:
                chunk = list(itertools.islice(it, 20000))
                if not chunk:
                    break
                push(chunk)
                cands.sort()
                del cands[200:]
    else:
        rng = np.random.default_rng(seed)
        sizes = rng.integers(2, kmax + 1, N_RANDOM)
        for i in range(0, N_RANDOM, 20000):
            push([tuple(rng.choice(nb, k, replace=False)) for k in sizes[i:i + 20000]])
            cands.sort()
            del cands[200:]
        best = list(cands[0][2])
        while True:  # 1-block swap hill-climbing
            rest = [b for b in range(nb) if b not in best]
            nbrs = [tuple(sorted([x for x in best if x != o] + [n])) for o in best for n in rest]
            A_ = np.zeros((len(nbrs), nb), bool)
            for i, s in enumerate(nbrs):
                A_[i, list(s)] = True
            J, *_ = evaluate(A_, uk, cnt, CLASSES_DIONI)
            j = int(np.argmin(J))
            cur = evaluate(np.isin(np.arange(nb), best)[None], uk, cnt, CLASSES_DIONI)[0][0]
            if J[j] < cur - 1e-12:
                best = list(nbrs[j])
                cands.append((float(J[j]), len(best), tuple(best)))
            else:
                break
        cands.sort()
        del cands[200:]
    return cands


def patch_hashes(img, ys, xs):
    out = []
    for y, x in zip(ys, xs):
        out.append(hashlib.sha1(np.ascontiguousarray(img[y - A:y + A, x - A:x + A]).tobytes()).hexdigest())
    return out


def main():
    assert sha(PROTO) == PROTO_SHA, "protocol changed since freezing: write an amendment first"
    assert not (C / "split.json").exists(), "already prepared (outputs are written once)"
    audit = {"protocol": "01_Protocols/HYRANK_PROTOCOL.md", "protocol_sha256": PROTO_SHA,
             "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    # 1. input hashes
    ref = dict(reversed(l.split()) for l in (D / "meta/extracted_sha256.txt").read_text().splitlines())
    got = {k: sha(X / k) for k in ref}
    assert got == ref, {k: (got[k], ref[k]) for k in ref if got[k] != ref[k]}
    audit["inputs_sha256"] = got
    log("inputs verified")
    dx = tifffile.imread(X / "TrainingSet/Dioni.tif")
    dg = tifffile.imread(X / "TrainingSet/Dioni_GT.tif").astype(np.int64)
    lx = tifffile.imread(X / "TrainingSet/Loukia.tif")
    lg = tifffile.imread(X / "TrainingSet/Loukia_GT.tif").astype(np.int64)
    H, W, B = dx.shape
    assert B == 176 and dx.dtype == np.int16 and lx.shape[2] == 176
    # 2. Dioni anchors and the block search
    ys, xs, lab, lost_border = anchors(dg)
    audit["dioni"] = {"shape": [H, W, B], "labelled": {int(c): int((dg == c).sum()) for c in CLASSES_DIONI},
                      "lost_to_border": lost_border, "anchors_in_image": len(ys),
                      "all_zero_pixels": int((dx == 0).all(2).sum()),
                      "labelled_all_zero_pixels": int(((dx == 0).all(2) & (dg > 0)).sum())}
    allc = []
    for name, rows, w in GRIDS:
        uk, cnt, nb = groups(ys, xs, lab, H, W, rows, w)
        cands = search(uk, cnt, nb, rows, 20261201)
        log(f"grid {name}: {nb} blocks, best J {cands[0][0]:.4f} with {cands[0][1]} val blocks")
        allc += [(j, k, name, s) for j, k, s in cands[:50]]
    allc.sort(key=lambda t: (round(t[0], 12), t[1], t[2], t[3]))
    Jb, kb, gname, sub = allc[0]
    rows, w = {g: (r, w_) for g, r, w_ in GRIDS}[gname]
    audit["split_search"] = {"objective": "mean|f_c-0.25| + 0.25*#(val<20) + 0.25*#(train<50) + 0.5*lost",
                             "grids": GRIDS, "random_subsets_2row": N_RANDOM, "rng": 20261201,
                             "top10": [{"J": j, "val_blocks": list(s), "grid": g} for j, _, g, s in allc[:10]],
                             "chosen": {"grid": gname, "val_blocks": list(sub), "J": Jb}}
    rh, ncols, nb = block_layout(H, W, rows, w)
    isval = np.zeros(nb, bool)
    isval[list(sub)] = True
    bmap = (np.arange(H)[:, None] // rh) * ncols + (np.arange(W)[None, :] // w)
    val_region = isval[bmap]
    own = val_region[ys, xs]
    keep = np.ones(len(ys), bool)
    for dy in (-A, A - 1):
        for dx_ in (-A, A - 1):
            keep &= val_region[ys + dy, xs + dx_] == own
    tr_i, va_i = np.nonzero(keep & ~own)[0], np.nonzero(keep & own)[0]
    log(f"chosen {gname} val blocks {list(sub)}: train {len(tr_i)}, val {len(va_i)} anchors")
    # 3. Loukia sealed test
    lys, lxs, llab, llost = anchors(lg)
    # 4. leakage checks
    occ_tr = np.zeros((H, W), bool)
    occ_va = np.zeros((H, W), bool)
    for idx, occ in ((tr_i, occ_tr), (va_i, occ_va)):
        for y, x in zip(ys[idx], xs[idx]):
            occ[y - A:y + A, x - A:x + A] = True
    overlap = int((occ_tr & occ_va).sum())
    assert overlap == 0, overlap
    h_tr = patch_hashes(dx, ys[tr_i], xs[tr_i])
    h_va = patch_hashes(dx, ys[va_i], xs[va_i])
    h_te = patch_hashes(lx, lys, lxs)
    dup = {"train_within": len(h_tr) - len(set(h_tr)), "val_within": len(h_va) - len(set(h_va)),
           "test_within": len(h_te) - len(set(h_te)), "train_val": len(set(h_tr) & set(h_va)),
           "train_test": len(set(h_tr) & set(h_te)), "val_test": len(set(h_va) & set(h_te))}
    vd = np.ascontiguousarray(dx.reshape(-1, B)).view(np.dtype((np.void, 2 * B))).ravel()
    vl = np.ascontiguousarray(lx.reshape(-1, B)).view(np.dtype((np.void, 2 * B))).ravel()
    nzd = ~(dx.reshape(-1, B) == 0).all(1)
    nzl = ~(lx.reshape(-1, B) == 0).all(1)
    common = np.intersect1d(np.unique(vd[nzd]), np.unique(vl[nzl]))
    dup["pixel_spectra_dioni_loukia"] = int(len(common))
    audit["leakage"] = {"train_val_footprint_overlap_px": overlap, "exact_duplicates": dup,
                        "train_region_px": int((~val_region).sum()), "val_region_px": int(val_region.sum())}
    log("leakage checks", audit["leakage"])
    assert dup["train_val"] == 0 and dup["train_test"] == 0 and dup["val_test"] == 0, dup
    # 5. calibration from the TRAIN-region pixels only
    trpix = dx[~val_region].astype(np.float64)  # (n, 176)
    q = np.percentile(trpix, [0.01, 99.99], axis=0)
    params = {"global_max": [[0.0, float(trpix.max())]] * B,
              "perband_q9999": [[float(q[0, b]), float(q[1, b])] for b in range(B)]}
    for lv, nm in ((256, "perband_mse"), (64, "perband_mse6")):
        params[nm] = [list(mse_range(trpix[:, b], levels=lv)) for b in range(B)]
        log(f"{nm} done")
    for nm, pr in params.items():
        assert all(hi > lo for lo, hi in pr), nm
    # write outputs (once)
    C.mkdir(parents=True, exist_ok=True)
    S.mkdir(parents=True, exist_ok=True)
    np.save(C / "dioni_x.npy", np.ascontiguousarray(dx))
    for nm, idx in (("train", tr_i), ("val", va_i)):
        np.save(C / f"{nm}_yx.npy", np.stack([ys[idx], xs[idx]], 1).astype(np.int32))
        np.save(C / f"{nm}_y.npy", (lab[idx] - 1).astype(np.uint8))  # class index = label - 1 (14 outputs)
    np.save(S / "loukia_yx.npy", np.stack([lys, lxs], 1).astype(np.int32))
    np.save(S / "loukia_y.npy", (llab - 1).astype(np.uint8))
    for p in (S / "loukia_yx.npy", S / "loukia_y.npy"):
        os.chmod(p, stat.S_IRUSR)
    (C / "input_params.json").write_text(json.dumps({"params": params, "derived": "Dioni TRAIN-region pixels only "
                                                     f"({int((~val_region).sum())} px x 176 bands, no subsampling)"},
                                                    indent=1))
    split = {"grid": gname, "rows": rows, "block_cols": w, "row_height": rh, "val_blocks": list(sub),
             "anchor": "patch rows y-8..y+7, cols x-8..x+7", "patch": P}
    (C / "split.json").write_text(json.dumps(split, indent=1))
    cnt = lambda a: {int(c) + 1: int(n) for c, n in sorted(Counter(a.tolist()).items())}  # noqa: E731
    audit["support"] = {"train": cnt(lab[tr_i] - 1), "val": cnt(lab[va_i] - 1),
                        "dioni_lost_to_footprint_rule": cnt(lab[~keep] - 1),
                        "test_loukia": {int(k): int(v) for k, v in sorted(Counter(llab.tolist()).items())},
                        "test_lost_to_border": llost,
                        "test_classes_absent_from_training": sorted(set(llab.tolist()) - set(CLASSES_DIONI))}
    audit["outputs_sha256"] = {str(p.relative_to(D)): sha(p) for p in sorted(list(C.glob("*")) + list(S.glob("*.npy")))}
    audit["sealed"] = {"labels_sha256": sha(S / "loukia_y.npy"), "anchors_sha256": sha(S / "loukia_yx.npy")}
    audit["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (D / "prep_audit.json").write_text(json.dumps(audit, indent=1))
    log("support", json.dumps(audit["support"]))
    log("written", D / "prep_audit.json")


if __name__ == "__main__":
    main()
