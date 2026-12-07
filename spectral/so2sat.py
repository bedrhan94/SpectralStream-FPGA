"""
So2Sat LCZ42 v4 loader for V3 (interface of dataloaders.eurosat: info(), load()), with explicit test isolation.

Datasets: so2sat_<variant>_b<bits>, e.g. so2sat_global_max_b8 (frozen-style), so2sat_perband_mse_b8 (8-bit per-band),
so2sat_perband_mse6_b6 (6-bit per-band, the CF1 input). The uint16 bands are converted on the fly with the
TRAIN-only parameters of cache/input_params.json (no converted copy on disk). All 10 Sentinel-2 bands, 10 x 32 x 32.

Test isolation (not only read-only files):
  - load() returns ONLY "train" and "val"; there is no code path from load() to the test split. Code that asks for
    data["test"] fails (KeyError) - fail closed.
  - load_sealed_test(dataset, purpose) returns the test images + labels only if
      (1) V3/06_Results/V3_FREEZE.json exists (complete method, baselines, metrics and protocol frozen),
      (2) the environment variable SATX_SEALED_EVAL equals that record's sha256 (deliberate unlock),
      (3) the labels' sha256 equals the one recorded at preparation (prep_audit.json);
    and every attempt (granted or refused) is appended to sealed/ACCESS_LOG.jsonl with time, purpose, caller, pid.
"""
import hashlib
import inspect
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

V3 = Path(os.environ.get("SATX_V3_ROOT") or Path(__file__).resolve().parents[1])
D = V3 / "08_Datasets/So2Sat_LCZ42"
C = D / "cache"
SEAL = D / "sealed"
FREEZE = V3 / "06_Results/V3_FREEZE.json"
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


def parse(dataset):
    v = dataset[len("so2sat_"):]
    head, _, tail = v.rpartition("_b")
    assert head and tail.isdigit(), dataset
    return head, int(tail)


def info(dataset):
    variant, bits = parse(dataset)
    return {"dir": "So2Sat_LCZ42", "shape": (10, 32, 32), "classes": 17,
            **({"input_bits": bits} if bits != 8 else {}), "variant": variant}


def lut(lo, hi, bits):
    top = (1 << bits) - 1
    v = np.arange(65536, dtype=np.float64)
    return np.clip(np.round((v - lo) * float(top) / (hi - lo)), 0, top).astype(np.uint8)


def convert(x16, dataset):
    variant, bits = parse(dataset)
    reg = json.loads((C / "input_params.json").read_text())["params"]
    if variant in reg:  # the registered (prepared) variants, unchanged
        params = reg[variant]
    else:  # 2026-11-30: TRAIN-only development candidates (scripts/input_clip_diag.py), e.g. perband_q9999
        params = json.loads((D / "dev_params/input_params_dev.json").read_text())["params"][variant]
    out = np.empty(x16.shape, np.uint8)
    for b, (lo, hi) in enumerate(params):
        tab = lut(lo, hi, bits)
        for i in range(0, len(x16), 65536):
            out[i:i + 65536, b] = tab[np.asarray(x16[i:i + 65536, b])]
    return out


def load(dataset, device="cpu"):
    """TRAIN and VAL only (city-disjoint, pre-registered). The test split is not reachable from here."""
    x = np.load(C / "all_train_x.npy", mmap_mode="r")
    y = np.load(C / "all_train_y.npy")
    is_val = np.load(C / "all_train_is_val.npy")
    out = {}
    for split, m in (("train", ~is_val), ("val", is_val)):
        idx = np.nonzero(m)[0]
        xs = convert(x[idx], dataset)  # uint16 rows of this split -> k-bit uint8 (in memory only)
        out[split] = (torch.from_numpy(xs).to(device), torch.from_numpy(y[idx].astype(np.int64)).to(device))
    return out


def _log(entry):
    SEAL.mkdir(parents=True, exist_ok=True)
    with open(SEAL / "ACCESS_LOG.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def load_sealed_test(dataset, purpose, device="cpu"):
    caller = [f"{fr.filename}:{fr.lineno}" for fr in inspect.stack()[1:4]]
    entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dataset": dataset, "purpose": purpose,
             "pid": os.getpid(), "caller": caller}
    reason = None
    if not FREEZE.exists():
        reason = "no V3_FREEZE.json: the method, baselines, metrics and protocol are not frozen"
    elif os.environ.get("SATX_SEALED_EVAL") != hashlib.sha256(FREEZE.read_bytes()).hexdigest():
        reason = "SATX_SEALED_EVAL does not equal sha256(V3_FREEZE.json)"
    else:
        rec = json.loads((D / "prep_audit.json").read_text())["test"]["labels_sha256"]
        if hashlib.sha256((SEAL / "test_labels.npy").read_bytes()).hexdigest() != rec:
            reason = "sealed label file hash differs from the preparation record"
    entry["granted"] = reason is None
    entry["reason"] = reason
    _log(entry)
    if reason:
        raise PermissionError(f"sealed So2Sat test access refused: {reason}")
    x = convert(np.load(C / "test_x.npy", mmap_mode="r"), dataset)
    y = np.load(SEAL / "test_labels.npy").astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
