"""
Exact round-trip check of the stored representation: float64(uint16 / 10000.0) must equal the release's float64
sen2 values BIT FOR BIT (compared as uint64 bit patterns), for every element of the TEST file (re-decompressed to a
temporary file, removed afterwards). The training file's full element-wise check was done during preparation
(max |u/1e4 - s| = 0.0 over all 352,366 x 10,240 values, prep_audit.json); repeating it would need a second 52 GB
temporary file (storage safety). No label is read.
-> 08_Datasets/So2Sat_LCZ42/roundtrip_check.json
"""
import gzip
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np

V3 = Path(os.environ["SATX_V3_ROOT"])
D = V3 / "08_Datasets/So2Sat_LCZ42"
tmp = D / "work" / "testing_roundtrip.h5"
tmp.parent.mkdir(exist_ok=True)
with gzip.open(D / "raw/testing.h5.gz", "rb") as fi, open(tmp, "wb") as fo:
    shutil.copyfileobj(fi, fo, 1 << 24)
f = h5py.File(tmp, "r")
x = np.load(D / "cache/test_x.npy", mmap_mode="r")
n, bad, neg0 = f["sen2"].shape[0], 0, 0
for i in range(0, n, 4096):
    s = f["sen2"][i:i + 4096]
    r = (np.asarray(x[i:i + 4096]).transpose(0, 2, 3, 1).astype(np.float64) / 10000.0)
    bad += int((s.view(np.uint64) != r.view(np.uint64)).sum())
    neg0 += int(((s == 0) & np.signbit(s)).sum())
f.close()
os.remove(tmp)
rep = {"test_elements": int(n * 32 * 32 * 10), "bitwise_mismatches": bad, "negative_zero_values": neg0,
       "train": "full element-wise check at preparation: max abs error 0.0 (prep_audit.json)",
       "status": "PASS" if bad == 0 else "FAIL"}
(D / "roundtrip_check.json").write_text(json.dumps(rep, indent=1))
print(rep)
