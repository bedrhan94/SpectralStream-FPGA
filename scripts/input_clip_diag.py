"""
So2Sat input-calibration diagnostics (development; TRAIN-derived parameters, TRAIN and VAL clipping statistics).

For every registered input variant (cache/input_params.json) and for train-only robust candidates, per band:
  - the fraction of pixels clipped at the low / high end, on a TRAIN sample (the one the parameters came from:
    20,000 train patches, rng seed 0, as prepare_so2sat.py) and on a VAL sample (20,000 val patches, seed 1);
  - the quantization step (uint16 units per code), the number of codes in use and the code entropy (bits);
  - the train percentiles that define the robust candidates.
The test split is never read (only all_train_* files, i.e. train + val).

Robust candidates (parameters from the TRAIN sample only; fixed rule, no accuracy feedback):
  perband_q9999: per band [q 0.01 %, q 99.99 %]   (b8 and b6)
  global_q9999:  one range [0, q 99.99 % over all bands]   (b8)
-> 06_Results/statistics/input_clip_diag.json, 06_Results/tables/input_clip_diag.md,
   08_Datasets/So2Sat_LCZ42/dev_params/input_params_dev.json (robust candidates, used by so2sat.py as an overlay)
"""
import json
import os
import time
from pathlib import Path

import numpy as np

V3 = Path(os.environ["SATX_V3_ROOT"])
D = V3 / "08_Datasets/So2Sat_LCZ42"
C = D / "cache"
BANDS = json.loads((C / "input_params.json").read_text())["bands"]
REG = json.loads((C / "input_params.json").read_text())["params"]
VARIANTS = [("global_max", 8), ("perband_mse", 8), ("perband_mse6", 6)]


def codes(v, lo, hi, bits):
    top = (1 << bits) - 1
    return np.clip(np.round((v - lo) * float(top) / (hi - lo)), 0, top).astype(np.int64)


def band_stats(v, lo, hi, bits):
    q = codes(v, lo, hi, bits)
    top = (1 << bits) - 1
    h = np.bincount(q, minlength=top + 1).astype(np.float64)
    p = h[h > 0] / h.sum()
    return {"clip_low": float((v < lo - 0.5 * (hi - lo) / top).mean()), "clip_high": float((v > hi + 0.5 * (hi - lo) / top).mean()),
            "sat_high_code": float((q == top).mean()), "step": (hi - lo) / top, "codes_used": int((h > 0).sum()),
            "entropy_bits": float(-(p * np.log2(p)).sum())}


def main():
    t0 = time.time()
    x = np.load(C / "all_train_x.npy", mmap_mode="r")
    is_val = np.load(C / "all_train_is_val.npy")
    tr, va = np.nonzero(~is_val)[0], np.nonzero(is_val)[0]
    rng = np.random.default_rng(0)  # identical draw to prepare_so2sat.py (train sample of the parameters)
    i_tr = np.sort(rng.choice(tr, 20000, replace=False))
    i_va = np.sort(np.random.default_rng(1).choice(va, 20000, replace=False))
    s_tr = np.asarray(x[i_tr], dtype=np.float64)  # (N, 32, 32, 10) or (N, 10, 32, 32)
    s_va = np.asarray(x[i_va], dtype=np.float64)
    band_axis = 1 if s_tr.shape[1] == 10 else 3
    tb = lambda s, b: np.take(s, b, axis=band_axis).ravel()  # noqa: E731
    pct = [0.01, 0.1, 1, 50, 99, 99.9, 99.99]
    perc = {BANDS[b]: dict(zip([str(p) for p in pct], np.percentile(tb(s_tr, b), pct).tolist())) | {"max": float(tb(s_tr, b).max())}
            for b in range(10)}
    allq = float(np.percentile(s_tr.ravel()[::7], 99.99))
    cand = {"perband_q9999": [[perc[b]["0.01"], perc[b]["99.99"]] for b in BANDS],
            "global_q9999": [[0.0, allq]] * 10}
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "train_sample": "20,000 train patches, seed 0",
           "val_sample": "20,000 val patches, seed 1", "percentiles_train": perc, "candidates": cand, "variants": {}}
    rows = []
    for name, bits in VARIANTS + [("perband_q9999", 8), ("perband_q9999", 6), ("global_q9999", 8)]:
        prm = REG.get(name) or cand[name]
        key = f"{name}_b{bits}"
        out["variants"][key] = {"registered": name in REG, "params": prm, "bands": {}}
        for b in range(10):
            lo, hi = prm[b]
            st = {"train": band_stats(tb(s_tr, b), lo, hi, bits), "val": band_stats(tb(s_va, b), lo, hi, bits)}
            out["variants"][key]["bands"][BANDS[b]] = st
            rows.append((key, BANDS[b], st))
    (V3 / "06_Results/statistics/input_clip_diag.json").write_text(json.dumps(out, indent=1))
    dev = D / "dev_params"
    dev.mkdir(exist_ok=True)
    pd = dev / "input_params_dev.json"
    if not pd.exists():  # immutable once written
        pd.write_text(json.dumps({"params": cand, "derived": "TRAIN sample of prepare_so2sat.py (20,000 patches, seed 0); "
                                  "scripts/input_clip_diag.py", "bands": BANDS}, indent=1))
    L = ["# So2Sat input calibration diagnostics (TRAIN-derived parameters; clipping on TRAIN and VAL samples)", "",
         "Clip high = fraction of pixels above the range by more than half a step (information lost); codes = codes in use "
         "of 2^bits; H = code entropy in bits. `perband_q9999` / `global_q9999` are train-only robust candidates "
         "(`scripts/input_clip_diag.py`). Test split not read.", "",
         "| Variant | Band | Step (DN) | Clip high train % | Clip high val % | Clip low val % | Codes train | H train | H val |",
         "|---|---|---|---|---|---|---|---|---|"]
    for key, b, st in rows:
        t, v = st["train"], st["val"]
        L.append(f"| {key} | {b} | {t['step']:.1f} | {100 * t['clip_high']:.3f} | {100 * v['clip_high']:.3f} | "
                 f"{100 * v['clip_low']:.3f} | {t['codes_used']} | {t['entropy_bits']:.2f} | {v['entropy_bits']:.2f} |")
    L += ["", "Mean over bands:", "", "| Variant | Clip high train % | Clip high val % | H train | H val |", "|---|---|---|---|---|"]
    for key in out["variants"]:
        bs = out["variants"][key]["bands"].values()
        m = lambda s, k: 100 * np.mean([x[s][k] for x in bs]) if "clip" in k else np.mean([x[s][k] for x in bs])  # noqa: E731
        L.append(f"| {key} | {m('train', 'clip_high'):.3f} | {m('val', 'clip_high'):.3f} | {m('train', 'entropy_bits'):.2f} | "
                 f"{m('val', 'entropy_bits'):.2f} |")
    (V3 / "06_Results/tables/input_clip_diag.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-(len(out["variants"]) + 2):]))
    print(json.dumps(perc, indent=0)[:1500])
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
