"""Characterise the duplicates found by prepare_so2sat.py, from images and geo metadata only (no test labels)."""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

V3 = Path(os.environ["SATX_V3_ROOT"])
C = V3 / "08_Datasets/So2Sat_LCZ42/cache"
xa = np.load(C / "all_train_x.npy", mmap_mode="r")
xt = np.load(C / "test_x.npy", mmap_mode="r")
isv = np.load(C / "all_train_is_val.npy")
city_a, city_t = np.load(C / "all_train_city.npy"), np.load(C / "test_city.npy")
tfw_a, tfw_t = np.load(C / "all_train_tfw.npy"), np.load(C / "test_tfw.npy")


def sig(b, rad):
    if rad:
        b = np.rint(b.reshape(len(b), 10, 8, 4, 8, 4).mean((3, 5)) / 100.0).astype(np.int32)
    return [hashlib.sha1(r.tobytes()).hexdigest() for r in np.ascontiguousarray(b)]


def table(x, rad):
    d = defaultdict(list)
    for i in range(0, len(x), 8192):
        for j, s in enumerate(sig(np.asarray(x[i:i + 8192]), rad)):
            d[s].append(i + j)
    return d


out = {}
te = table(xt, False)
dups = [v for v in te.values() if len(v) > 1]
out["test_exact_groups"] = [{"indices": v, "cities": sorted(set(city_t[v].tolist())),
                             "same_location": len({tuple(tfw_t[i, 4:6]) for i in v}) == 1,
                             "max_value": int(np.asarray(xt[v[0]]).max()), "mean": float(np.asarray(xt[v[0]]).mean())}
                            for v in dups]
ra, rt = table(xa, True), table(xt, True)
cross = []
for s in set(ra) & set(rt):
    for i in ra[s]:
        for j in rt[s]:
            cross.append({"train_idx": i, "train_city": str(city_a[i]), "is_val": bool(isv[i]), "test_idx": j,
                          "test_city": str(city_t[j]), "mean_reflectance": float(np.asarray(xa[i]).mean()) / 1e4,
                          "std_reflectance": float(np.asarray(xa[i]).std()) / 1e4})
tv = []
for s, idx in ra.items():
    tr = [i for i in idx if not isv[i]]
    va = [i for i in idx if isv[i]]
    for i in tr:
        for j in va:
            tv.append({"train_city": str(city_a[i]), "val_city": str(city_a[j]),
                       "mean_reflectance": float(np.asarray(xa[i]).mean()) / 1e4,
                       "std_reflectance": float(np.asarray(xa[i]).std()) / 1e4})
out["radiometric_train_test"] = cross
out["radiometric_train_val"] = tv
(V3 / "08_Datasets/So2Sat_LCZ42/duplicate_inspection.json").write_text(json.dumps(out, indent=1))
print("test exact groups:", len(dups), "sizes", sorted(len(v) for v in dups)[:10],
      "same location:", sum(g["same_location"] for g in out["test_exact_groups"]))
print("cities of test dup groups:", sorted({c for g in out["test_exact_groups"] for c in g["cities"]}))
print("cross radiometric train-test:", [(c["train_city"], c["test_city"], round(c["mean_reflectance"], 4),
                                        round(c["std_reflectance"], 4)) for c in cross])
print("cross radiometric train-val:", [(c["train_city"], c["val_city"], round(c["mean_reflectance"], 4),
                                       round(c["std_reflectance"], 4)) for c in tv])
