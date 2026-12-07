"""
So2Sat LCZ42 v4 preparation per 01_Protocols/SO2SAT_DATA_PROTOCOL.md (frozen before this script ran).

  v3x py 02_Software/prepare_so2sat.py

1. gunzip training.h5.gz / testing.h5.gz into work/ (derived, removed at the end; the verified .gz stay)
2. Sentinel-2 (10 bands) -> uint16 NCHW = round(10000 * reflectance), clip [0, 65535]; reconstruction error reported.
   Sentinel-1 is not read. One-hot labels -> uint8 class index (checked one-hot).
3. TEST labels -> sealed/test_labels.npy (mode 0400, sha256 recorded; never printed or summarized here).
4. VAL = held-out whole training cities by the pre-registered rule (training labels only).
5. Exact / geometric / radiometric duplicate checks within and across TRAIN, VAL, TEST; city disjointness.
6. Per-band input ranges (perband_mse, 256 and 64 levels; global_max) from TRAIN only.
-> 08_Datasets/So2Sat_LCZ42/cache/*.npy, split.json, prep_audit.json, input_params.json
"""
import gzip
import hashlib
import json
import os
import shutil
import stat
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

SATX = Path(os.environ["SATX_ROOT"])
V3 = Path(os.environ["SATX_V3_ROOT"])
D = V3 / "08_Datasets/So2Sat_LCZ42"
RAW, WORK, CACHE, SEAL = D / "raw", D / "work", D / "cache", D / "sealed"
sys.path.insert(0, str(Path(os.environ["SS_ROOT"]) / "software"))
from preprocessing.ms_input_quant import mse_range  # noqa: E402

BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
CH = 8192


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gunzip(name):
    out = WORK / name
    if out.exists() and out.stat().st_size > 0:
        return out
    tmp = WORK / (name + ".part")
    with gzip.open(RAW / (name + ".gz"), "rb") as fi, open(tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 24)
    tmp.replace(out)
    return out


def extract(split, h5):
    f = h5py.File(h5, "r")
    n = f["sen2"].shape[0]
    x = np.lib.format.open_memmap(CACHE / f"{split}_x.npy", "w+", np.uint16, (n, 10, 32, 32))
    y = np.empty(n, np.uint8)
    err, clipped, onehot_bad = 0.0, 0, 0
    for i in range(0, n, CH):
        s = f["sen2"][i:i + CH]                      # (b, 32, 32, 10) float64 reflectance
        v = np.rint(s * 10000.0)
        clipped += int(((v < 0) | (v > 65535)).sum())
        u = np.clip(v, 0, 65535).astype(np.uint16)
        err = max(err, float(np.abs(u.astype(np.float64) / 10000.0 - s).max()))
        x[i:i + len(s)] = u.transpose(0, 3, 1, 2)
        lab = f["label"][i:i + CH]
        onehot_bad += int((np.abs(lab.sum(1) - 1) > 1e-9).sum() + (lab.max(1) != 1).sum())
        y[i:i + len(s)] = lab.argmax(1)
        log(split, i + len(s), "/", n)
    x.flush()
    return n, y, {"max_reconstruction_error_reflectance": err, "clipped_values": clipped, "non_onehot_labels": onehot_bad}


def geo(name):
    g = h5py.File(RAW / name, "r")
    return {"city": np.array([c.decode() for c in g["city"][:]]), "epsg": g["epsg"][:, 0].astype(np.int32),
            "tfw": g["tfw"][:].astype(np.float64)}


def choose_val(y, city):
    cities = sorted(set(city))
    n_cls = 17
    present = set(np.unique(y).tolist())
    cnt = {c: np.bincount(y[city == c], minlength=n_cls) for c in cities}
    tot = sum(cnt.values())
    rng = np.random.default_rng(20261129)
    best = None
    for draw in range(20000):
        k = int(rng.integers(3, 12))
        sub = sorted(rng.choice(cities, k, replace=False).tolist())
        v = sum(cnt[c] for c in sub)
        frac = v.sum() / tot.sum()
        if not 0.12 <= frac <= 0.18 or set(np.nonzero(v)[0].tolist()) != present:
            continue
        t = tot - v
        l1 = float(np.abs(v / v.sum() - t / t.sum()).sum())
        if best is None or l1 < best[0]:
            best = (l1, draw, sub, float(frac))
    return {"val_cities": best[2], "l1_class_distribution": best[0], "draw": best[1], "val_fraction": best[3],
            "train_cities": [c for c in cities if c not in best[2]]}


def footprint_overlaps(geos_a, geos_b=None):
    """count footprint overlaps (same EPSG, upper-left within 320 m in x and y) within a or between a and b"""
    def keys(g):
        return [(int(e), float(t[4]), float(t[5])) for e, t in zip(g["epsg"], g["tfw"])]
    ka = keys(geos_a)
    grid = defaultdict(list)
    for i, (e, xx, yy) in enumerate(ka):
        grid[(e, int(xx // 320), int(yy // 320))].append(i)
    pairs = 0
    if geos_b is None:
        for i, (e, xx, yy) in enumerate(ka):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((e, int(xx // 320) + dx, int(yy // 320) + dy), []):
                        if j > i and abs(ka[j][1] - xx) < 320 and abs(ka[j][2] - yy) < 320:
                            pairs += 1
        return pairs, []
    hits = []
    for i, (e, xx, yy) in enumerate(keys(geos_b)):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((e, int(xx // 320) + dx, int(yy // 320) + dy), []):
                    if abs(ka[j][1] - xx) < 320 and abs(ka[j][2] - yy) < 320:
                        hits.append((j, i))
    return len(hits), hits


def main():
    for p in (WORK, CACHE, SEAL):
        p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    audit = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bands": BANDS}
    log("gunzip testing"); h_te = gunzip("testing.h5")
    log("gunzip training"); h_tr = gunzip("training.h5")
    n_te, y_te, a_te = extract("test", h_te)
    np.save(SEAL / "test_labels.npy", y_te)
    os.chmod(SEAL / "test_labels.npy", stat.S_IRUSR)
    audit["test"] = {"n": n_te, **a_te, "labels_sha256": hashlib.sha256((SEAL / "test_labels.npy").read_bytes()).hexdigest(),
                     "labels": "SEALED (not summarized)"}
    del y_te
    n_all, y_all, a_tr = extract("all_train", h_tr)
    g_tr, g_te = geo("training_geo.h5"), geo("testing_geo.h5")
    assert len(g_tr["city"]) == n_all and len(g_te["city"]) == n_te
    split = choose_val(y_all, g_tr["city"])
    is_val = np.isin(g_tr["city"], split["val_cities"])
    np.save(CACHE / "all_train_y.npy", y_all)
    np.save(CACHE / "all_train_is_val.npy", is_val)
    for k, v in g_tr.items():
        np.save(CACHE / f"all_train_{k}.npy", v)
    for k, v in g_te.items():
        np.save(CACHE / f"test_{k}.npy", v)
    split["counts"] = {"train": int((~is_val).sum()), "val": int(is_val.sum()), "test": n_te}
    split["class_counts"] = {"train": np.bincount(y_all[~is_val], minlength=17).tolist(),
                             "val": np.bincount(y_all[is_val], minlength=17).tolist(), "test": "SEALED"}
    split["test_cities"] = sorted(set(g_te["city"]))
    cs = {"train": set(split["train_cities"]), "val": set(split["val_cities"]), "test": set(split["test_cities"])}
    split["city_disjoint"] = {f"{a}-{b}": not (cs[a] & cs[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    (CACHE / "split.json").write_text(json.dumps(split, indent=1))
    audit["all_train"] = {"n": n_all, **a_tr}
    log("split", split["counts"], split["val_cities"])
    # exact and radiometric duplicates
    xa = np.load(CACHE / "all_train_x.npy", mmap_mode="r")
    xt = np.load(CACHE / "test_x.npy", mmap_mode="r")

    def sigs(x):
        ex, rad = [], []
        for i in range(0, len(x), CH):
            b = np.ascontiguousarray(x[i:i + CH])
            ex += [hashlib.sha1(r.tobytes()).hexdigest() for r in b]
            pooled = np.rint(b.reshape(len(b), 10, 8, 4, 8, 4).mean((3, 5)) / 100.0).astype(np.int32)
            rad += [hashlib.sha1(r.tobytes()).hexdigest() for r in pooled]
        return np.array(ex), np.array(rad)
    ea, ra = sigs(xa)
    et, rt = sigs(xt)
    tr, va = ~is_val, is_val
    dup = {}
    for name, (e1, e2) in {"train-val": (ea[tr], ea[va]), "train-test": (ea[tr], et), "val-test": (ea[va], et)}.items():
        dup[name] = int(len(set(e1) & set(e2)))
    rdup = {}
    for name, (r1, r2) in {"train-val": (ra[tr], ra[va]), "train-test": (ra[tr], rt), "val-test": (ra[va], rt)}.items():
        rdup[name] = int(len(set(r1) & set(r2)))
    within = {s: int(len(v) - len(set(v))) for s, v in {"train": ea[tr], "val": ea[va], "test": et}.items()}
    # geometric overlaps
    sub = lambda g, m: {k: v[m] for k, v in g.items()}  # noqa: E731
    gt, gv = sub(g_tr, tr), sub(g_tr, va)
    geom = {"within_train_pairs": footprint_overlaps(gt)[0], "within_val_pairs": footprint_overlaps(gv)[0],
            "within_test_pairs": footprint_overlaps(g_te)[0],
            "train-val": footprint_overlaps(gt, gv)[0], "train-test": footprint_overlaps(gt, g_te)[0],
            "val-test": footprint_overlaps(gv, g_te)[0]}
    audit["duplicates"] = {"exact_within": within, "exact_cross": dup, "radiometric_cross": rdup, "geometric": geom}
    # input ranges from TRAIN only
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(np.nonzero(tr)[0], 20000, replace=False))
    sample = np.asarray(xa[idx], dtype=np.float64)
    params = {"global_max": [[0.0, float(np.asarray(xa[np.nonzero(tr)[0][::50]]).max())]] * 10}
    for lv, name in ((256, "perband_mse"), (64, "perband_mse6")):
        pr = []
        for b in range(10):
            v = sample[:, b].ravel()
            v = rng.choice(v, 2_000_000, replace=False)
            pr.append(list(mse_range(v, levels=lv)))
        params[name] = pr
    (CACHE / "input_params.json").write_text(json.dumps({"params": params, "derived": "TRAIN split only (val cities "
                                                         "excluded), 20,000 patches, 2 M pixels per band, seed 0",
                                                         "bands": BANDS}, indent=1))
    # remove the derived uncompressed h5 (the verified .gz files are the source)
    for p in (h_te, h_tr):
        os.remove(p)
    audit["work_files_removed"] = True
    audit["seconds"] = round(time.time() - t0)
    def sha_stream(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        return h.hexdigest()
    audit["outputs_sha256"] = {p.name: sha_stream(p) for p in sorted(CACHE.glob("*"))}
    (D / "prep_audit.json").write_text(json.dumps(audit, indent=1))
    log("done", json.dumps(audit["duplicates"]))


if __name__ == "__main__":
    main()
