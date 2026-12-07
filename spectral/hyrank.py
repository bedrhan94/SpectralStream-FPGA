"""
HyRANK loader for V3 (interface of dataloaders.eurosat: info(), load()), with explicit test isolation.
Protocol: 01_Protocols/HYRANK_PROTOCOL.md v1. Preparation: 02_Software/prepare_hyrank.py.

Datasets: hyrank_<variant>_b<bits>, variants global_max (F, original calibration), perband_q9999 (R8, train-derived
robust), perband_mse (P8), perband_mse6 (X', 6 bit). 176 native bands; samples are 176 x 16 x 16 patches whose anchor
pixel (label) is at (8, 8): rows y-8..y+7, columns x-8..x+7. Class index = HyRANK label - 1 (14 outputs; Dioni has 12
classes, 6 and 8 never occur in training).

Patches are built in memory from the int16 scene and the anchor index (no patch file on disk). The int16 -> k-bit
conversion uses the TRAIN-region parameters of cache/input_params.json.

Test isolation:
  - load() returns ONLY "train" and "val" (Dioni). There is no code path from load() to Loukia.
  - load_sealed_test(dataset, purpose) returns the Loukia patches + labels only if V3/06_Results/V3_FREEZE.json exists,
    SATX_SEALED_EVAL equals its sha256, and the sealed label file matches prep_audit.json; every attempt is logged in
    sealed/ACCESS_LOG.jsonl.

augment_d4: training augmentation (protocol §2) - a random dihedral transform about the anchor pixel.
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
D = V3 / "08_Datasets/HyRANK"
C = D / "cache"
SEAL = D / "sealed"
FREEZE = V3 / "06_Results/V3_FREEZE.json"
P, A, BANDS, NCLS = 16, 8, 176, 14


def parse(dataset):
    assert dataset.startswith("hyrank_"), dataset
    head, _, tail = dataset[len("hyrank_"):].rpartition("_b")
    assert head and tail.isdigit(), dataset
    return head, int(tail)


def info(dataset):
    variant, bits = parse(dataset)
    return {"dir": "HyRANK", "shape": (BANDS, P, P), "classes": NCLS,
            **({"input_bits": bits} if bits != 8 else {}), "variant": variant}


def codes(x16, dataset):
    """int16 (..., 176) -> k-bit uint8 codes with the TRAIN-region parameters of the variant"""
    variant, bits = parse(dataset)
    params = json.loads((C / "input_params.json").read_text())["params"][variant]
    top = (1 << bits) - 1
    lo = np.array([p[0] for p in params], np.float64)
    hi = np.array([p[1] for p in params], np.float64)
    v = x16.astype(np.float64)
    return np.clip(np.round((v - lo) * top / (hi - lo)), 0, top).astype(np.uint8)


def patches(scene_codes_hwc, yx):
    """(H, W, 176) uint8 codes + (N, 2) anchors -> (N, 176, 16, 16) uint8"""
    chw = np.ascontiguousarray(scene_codes_hwc.transpose(2, 0, 1))
    win = np.lib.stride_tricks.sliding_window_view(chw, (P, P), axis=(1, 2))  # (176, H-15, W-15, 16, 16)
    out = win[:, yx[:, 0] - A, yx[:, 1] - A]  # (176, N, 16, 16)
    return np.ascontiguousarray(out.transpose(1, 0, 2, 3))


def load(dataset, device="cpu"):
    """Dioni TRAIN and VAL only (spatial blocks, footprint-disjoint). Loukia is not reachable from here."""
    sc = codes(np.load(C / "dioni_x.npy"), dataset)
    out = {}
    for split in ("train", "val"):
        yx = np.load(C / f"{split}_yx.npy")
        y = np.load(C / f"{split}_y.npy").astype(np.int64)
        out[split] = (torch.from_numpy(patches(sc, yx)).to(device), torch.from_numpy(y).to(device))
    return out


def load_split_index(split):
    """anchors (N, 2) of a development split, in the order load() returns the patches"""
    assert split in ("train", "val"), split
    return np.load(C / f"{split}_yx.npy")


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
        rec = json.loads((D / "prep_audit.json").read_text())["sealed"]["labels_sha256"]
        if hashlib.sha256((SEAL / "loukia_y.npy").read_bytes()).hexdigest() != rec:
            reason = "sealed label file hash differs from the preparation record"
    entry["granted"] = reason is None
    entry["reason"] = reason
    _log(entry)
    if reason:
        raise PermissionError(f"sealed HyRANK test access refused: {reason}")
    import tifffile
    lx = tifffile.imread(D / "extracted/HyRANK_satellite/TrainingSet/Loukia.tif")
    yx = np.load(SEAL / "loukia_yx.npy")
    y = np.load(SEAL / "loukia_y.npy").astype(np.int64)
    x = patches(codes(lx, dataset), yx)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), yx


def augment_d4(x):
    """x: float (N, C, 16, 16), anchor at (8, 8). A uniformly random D4 element about the anchor pixel: pad one replicated
    row / column on the far side (17 x 17, anchor at the centre), transform, keep rows / columns 0..15."""
    n = x.shape[0]
    xp = torch.nn.functional.pad(x, (0, 1, 0, 1), mode="replicate")
    k = torch.randint(0, 8, (n,), device=x.device)
    out = torch.empty_like(x)
    for t in range(8):
        m = k == t
        if not bool(m.any()):
            continue
        v = xp[m]
        if t >= 4:
            v = v.flip(3)
        v = torch.rot90(v, t % 4, dims=(2, 3))
        out[m] = v[:, :, :P, :P]
    return out
