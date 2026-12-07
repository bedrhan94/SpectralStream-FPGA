"""
EuroSAT loaders with the interface of flow.data.load_cifar10: {"train"|"val"|"test": (x uint8 NCHW, y int64)} on a
device, integer input (no normalization). Built by scripts/satx prepare <dataset>.

Datasets:
  eurosat_rgb            3 x 64 x 64 uint8 JPEG pixels (01_Datasets/EuroSAT_RGB/cache/eurosat_rgb_uint8.npz)
  eurosat_ms_<variant>   13 x 64 x 64, the uint16 L1C bands converted to uint8 by the frozen protocol <variant>
                         (01_Datasets/EuroSAT_Multispectral/cache/eurosat_ms_<variant>_uint8.npz; see
                         02_Software/preprocessing/MULTISPECTRAL_INPUT_QUANTIZATION_PROTOCOL.md)
"""
import os
from pathlib import Path

import numpy as np
import torch

SATX = Path(os.environ.get("SATX_ROOT", Path(__file__).resolve().parents[2]))
DS = SATX / "01_Datasets"


def _so2sat():
    """V3 So2Sat module, importable also in queue jobs whose environment lacks the V3 PYTHONPATH"""
    import sys
    v3 = str(Path(os.environ["SS_ROOT"]) / "spectral")  # release layout
    if v3 not in sys.path:
        sys.path.insert(0, v3)
    import so2sat
    return so2sat


def info(dataset):
    if dataset.startswith("so2sat_"):  # V3 independent dataset (10_Spectral_CoDesign/V3/02_Software/so2sat.py)
        return _so2sat().info(dataset)
    if dataset == "eurosat_rgb":
        return {"dir": "EuroSAT_RGB", "shape": (3, 64, 64), "classes": 10,
                "cache": DS / "EuroSAT_RGB" / "cache" / "eurosat_rgb_uint8.npz"}
    if dataset.startswith("eurosat_ms_"):
        bits = ms_bits(dataset)[1]
        return {"dir": "EuroSAT_Multispectral", "shape": (13, 64, 64), "classes": 10,
                "cache": DS / "EuroSAT_Multispectral" / "cache" / f"{dataset}_uint8.npz",
                **({"input_bits": bits} if bits != 8 else {})}
    raise SystemExit(f"unknown dataset {dataset}")


def ms_bits(dataset):
    """'eurosat_ms_global_max_b6' -> ('global_max', 6); without a _b<k> suffix the frozen 8-bit protocol"""
    v = dataset[len("eurosat_ms_"):]
    head, _, tail = v.rpartition("_b")
    return (head, int(tail)) if head and tail.isdigit() else (v, 8)


def load(dataset, device="cpu"):
    if dataset.startswith("so2sat_"):  # train / val only; the sealed test split is not reachable from load()
        return _so2sat().load(dataset, device)
    i = info(dataset)

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    if dataset.startswith("eurosat_ms_"):  # converted on the fly from the uint16 cache with the frozen parameters
        import json
        from preprocessing.ms_input_quant import CACHE, PARAMS, convert
        variant, bits = ms_bits(dataset)
        allp = json.loads(PARAMS.read_text())["params"]
        if variant not in allp:  # co-design campaign variants; the frozen variants are never overridden
            allp = json.loads((Path(os.environ["SS_ROOT"]) / "configs" / "ms_input_params_cd.json")
                              .read_text())["params"]
        params = allp[variant]
        z = np.load(CACHE)
        out = {s: (t(convert(z[f"x_{s}"], params, quantize=variant != "float_ref", bits=bits)), t(z[f"y_{s}"]))
               for s in ("train", "val", "test")}
        want = torch.float32 if variant == "float_ref" else torch.uint8
    else:
        p = i["cache"]
        if not p.exists():
            raise SystemExit(f"{p} missing: run scripts/satx prepare {dataset}")
        z = np.load(p)
        out = {s: (t(z[f"x_{s}"]), t(z[f"y_{s}"])) for s in ("train", "val", "test")}
        want = torch.uint8
    for s, (x, _) in out.items():
        assert tuple(x.shape[1:]) == i["shape"] and x.dtype == want, (s, x.shape, x.dtype)
    return out
