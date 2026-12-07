"""
uint16 -> 8-bit input conversion candidates for EuroSAT MS (all 13 bands kept). Parameters come from the TRAIN split
only; val is used for error metrics and the (later) accuracy comparison; test is never read here.

Variants (per band b, x8 = clip(round((x - lo_b) * 255 / (hi_b - lo_b)), 0, 255), applied by a 65,536-entry LUT):
  global_max    one range for all bands: lo = 0, hi = max over all train pixels
  perband_max   lo = 0, hi_b = train max of band b
  perband_p999  lo_b = train 0.1th percentile, hi_b = train 99.9th percentile (robust clipping)
  perband_mse   quantization-aware calibration: [lo_b, hi_b] minimizing the mean squared reconstruction error of the
                8-bit quantizer on a train subsample (grid search), the input analogue of flow.quant's MSE clipping
  float_ref     perband_max scaling WITHOUT rounding (float32), the unquantized accuracy reference (float models only)

  scripts/satx msq params   -> 02_Software/preprocessing/ms_input_quant_params.json + 00_Audit/feasibility/ms_input_quant_errors.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SATX = Path(os.environ["SATX_ROOT"])
CACHE = SATX / "01_Datasets" / "EuroSAT_Multispectral" / "cache" / "eurosat_ms_uint16.npz"
PARAMS = Path(__file__).resolve().parent / "ms_input_quant_params.json"  # release layout
VARIANTS = ["global_max", "perband_max", "perband_p999", "perband_mse"]


def lut(lo, hi, quantize=True, bits=8):
    """bits < 8 (co-design campaign): the same range mapped to 2^bits - 1 levels; bits = 8 is the frozen protocol"""
    top = (1 << bits) - 1
    v = np.arange(65536, dtype=np.float64)
    y = (v - lo) * float(top) / (hi - lo)
    return np.clip(np.round(y), 0, top).astype(np.uint8) if quantize else y.astype(np.float32)


def convert(x16, params, quantize=True, bits=8):
    """x16 uint16 [N, 13, H, W] -> uint8 (or float32 for the unquantized reference)"""
    out = np.empty(x16.shape, np.uint8 if quantize else np.float32)
    for b, (lo, hi) in enumerate(params):
        out[:, b] = lut(lo, hi, quantize, bits)[x16[:, b]]
    return out


def mse_range(v, levels=256, grid=40):
    """[lo, hi] minimizing mean((v - dequant(quant(v)))^2), lo from low percentiles, hi from high percentiles"""
    los = np.percentile(v, [0, 0.01, 0.1, 0.5, 1])
    his = np.percentile(v, np.linspace(98, 100, grid))
    best = None
    for lo in los:
        for hi in his:
            if hi <= lo:
                continue
            s = (hi - lo) / (levels - 1)
            q = np.clip(np.round((v - lo) / s), 0, levels - 1) * s + lo
            e = float(np.mean((v - q) ** 2))
            if best is None or e < best[0]:
                best = (e, float(lo), float(hi))
    return best[1], best[2]


def errors(x16, params):
    x = x16.astype(np.float64)
    res = []
    for b, (lo, hi) in enumerate(params):
        s = (hi - lo) / 255.0
        q = np.clip(np.round((x[:, b] - lo) / s), 0, 255) * s + lo
        sig = np.var(x[:, b])
        mse = float(np.mean((x[:, b] - q) ** 2))
        res.append({"snr_db": float(10 * np.log10(sig / mse)) if mse > 0 else None,
                    "clipped_frac": float(np.mean((x[:, b] < lo) | (x[:, b] > hi))),
                    "levels_used": int(len(np.unique(np.clip(np.round((x16[:, b] - lo) / s), 0, 255))))})
    return res


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "params":
        raise SystemExit("usage: satx msq params")
    z = np.load(CACHE)
    tr, va = z["x_train"], z["x_val"]
    flat = tr.transpose(1, 0, 2, 3).reshape(13, -1)
    rng = np.random.default_rng(0)
    sub = flat[:, rng.choice(flat.shape[1], 2_000_000, replace=False)].astype(np.float64)
    gmax = float(flat.max())
    P = {"global_max": [[0.0, gmax]] * 13,
         "perband_max": [[0.0, float(flat[b].max())] for b in range(13)],
         "perband_p999": [[float(np.percentile(flat[b], 0.1)), float(np.percentile(flat[b], 99.9))] for b in range(13)],
         "perband_mse": [list(mse_range(sub[b])) for b in range(13)]}
    P["float_ref"] = P["perband_max"]
    meta = {"computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source": "train split only (16,200 images)",
            "bands": [str(b) for b in z["bands"]], "params": P,
            "cache_sha256": json.loads((SATX / "01_Datasets/provenance/EuroSAT_MS_audit.json").read_text())["cache_sha256"]}
    PARAMS.write_text(json.dumps(meta, indent=1))
    err = {}
    for v in VARIANTS:
        e_tr, e_va = errors(tr[:4000], P[v]), errors(va[:2000], P[v])
        err[v] = {"train": e_tr, "val": e_va,
                  "val_mean_snr_db": float(np.mean([r["snr_db"] for r in e_va if r["snr_db"] is not None])),
                  "val_min_snr_db_band": meta["bands"][int(np.argmin([r["snr_db"] or 1e9 for r in e_va]))]}
    # host-side conversion overhead: one image, LUT path, single thread
    luts = [lut(lo, hi) for lo, hi in P["perband_p999"]]
    img = va[0]
    t0 = time.perf_counter()
    for _ in range(2000):
        np.stack([luts[b][img[b]] for b in range(13)])
    per_img_us = (time.perf_counter() - t0) / 2000 * 1e6
    t0 = time.perf_counter()
    convert(va, P["perband_p999"])
    batch_us = (time.perf_counter() - t0) / len(va) * 1e6
    out = {"variants": err, "host_overhead_us_per_image_single": per_img_us, "host_overhead_us_per_image_batched": batch_us,
           "note": "SNR = band variance / quantization MSE on train (first 4,000) and val (first 2,000) images"}
    (SATX / "00_Audit" / "feasibility" / "ms_input_quant_errors.json").write_text(json.dumps(out, indent=1))
    for v in VARIANTS:
        print(f"{v:14s} val mean SNR {err[v]['val_mean_snr_db']:.1f} dB, worst band {err[v]['val_min_snr_db_band']}, "
              f"SNR per band " + " ".join(f"{r['snr_db']:.0f}" for r in err[v]["val"]))
    print(f"host conversion: {per_img_us:.1f} µs/image single, {batch_us:.2f} µs/image batched")
    print("params:", json.dumps({v: [[round(a), round(b)] for a, b in P[v]] for v in VARIANTS}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
